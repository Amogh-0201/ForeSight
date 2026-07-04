"""ForeSight V2V — passive swarm monitor (god-view for the demo video).

This process is a pure OBSERVER. It never transmits on the V2V network and is
not required for the swarm to function -- kill it and the vehicles behave
identically. It does two read-only things:

  1. Opens the same UDP port in listen-only mode to *sniff* the raw V2V
     broadcasts (shown as a live packet feed) -- it only ever receives.
  2. Subscribes as a WebSocket client to each vehicle's own dashboard to learn
     positions + hazard state, then renders all four vehicles and all hazards in
     one frame (served on http://localhost:8800).

That single frame is what you screen-record for the submission.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections import deque
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import websockets

import protocol
from dashboard_server import DashboardServer
from spatial import grid_id
from transport import UdpBroadcastTransport

ROOT = os.path.join(os.path.dirname(__file__), "..")
CONFIG_DIR = os.path.join(ROOT, "config")
MONITOR_HTML = os.path.join(os.path.dirname(__file__), "monitor.html")


class Monitor:
    def __init__(self, vehicles: list[dict], world: dict, *, monitor_port: int = 8800,
                 udp_port: int = protocol.UDP_PORT) -> None:
        self.vehicles = vehicles
        self.world = world
        self.monitor_port = monitor_port
        self.udp_port = udp_port

        self._latest: dict[str, dict] = {}          # vehicle_id -> latest snapshot
        self._packet_log: deque = deque(maxlen=20)  # sniffed raw broadcasts
        self._running = False
        self._tasks: list[asyncio.Task] = []
        self._udp: Optional[UdpBroadcastTransport] = None
        self._server: Optional[DashboardServer] = None

    # -- passive UDP sniff (receive only; broadcast() is never called) -------
    def _on_udp(self, data: bytes, addr) -> None:
        try:
            pkt = protocol.parse(data)
        except protocol.ProtocolError:
            return
        tel = pkt["telemetry"]
        self._packet_log.append({
            "reporter_id": pkt["device_id"],
            "hazard_type": protocol.packet_hazard_label(pkt),
            "grid_id": grid_id(tel["latitude"], tel["longitude"]),
        })

    # -- WebSocket subscriber to one vehicle's dashboard ---------------------
    async def _subscribe(self, vehicle_id: str, port: int) -> None:
        url = f"ws://localhost:{port}"
        while self._running:
            try:
                async with websockets.connect(url) as ws:
                    async for msg in ws:
                        self._latest[vehicle_id] = json.loads(msg)
            except Exception:
                await asyncio.sleep(1.0)  # vehicle not up yet / dropped -> retry

    # -- aggregate everything into one god-view snapshot ---------------------
    def snapshot(self) -> dict:
        vehicles = []
        hazards: dict[str, dict] = {}
        for snap in self._latest.values():
            vehicles.append({
                "id": snap["vehicle_id"],
                "type": snap.get("vehicle_type", ""),
                "position": snap["position"],
                "warning": snap.get("warning"),
            })
            for hz in snap.get("hazards", []):
                merged = hazards.setdefault(hz["grid_id"], {
                    "grid_id": hz["grid_id"], "lat": hz["lat"], "lng": hz["lng"],
                    "hazard_type": hz["hazard_type"], "state": "PENDING", "reporter_count": 0,
                })
                # Union view: most reporters seen anywhere; confirmed if anyone confirmed.
                merged["reporter_count"] = max(merged["reporter_count"], hz["reporter_count"])
                if hz["state"] == protocol.STATE_CONFIRMED:
                    merged["state"] = protocol.STATE_CONFIRMED
        vehicles.sort(key=lambda v: v["id"])
        return {
            "observer": True,
            "vehicles": vehicles,
            "hazards": list(hazards.values()),
            "packet_log": list(self._packet_log),
            "road": self.world["road"],
            "bounds": self.world["bounds"],
            "threshold": protocol.CONSENSUS_THRESHOLD,
        }

    async def start(self) -> None:
        self._running = True
        # 1) passive UDP listener
        self._udp = UdpBroadcastTransport(port=self.udp_port, on_datagram=self._on_udp)
        await self._udp.start()
        # 2) god-view HTTP + WS server
        with open(MONITOR_HTML, encoding="utf-8") as fh:
            html = fh.read()
        self._server = DashboardServer(self.snapshot, self.monitor_port, html)
        await self._server.start()
        # 3) subscribe to each vehicle's dashboard
        for v in self.vehicles:
            self._tasks.append(asyncio.create_task(self._subscribe(v["id"], v["dash_port"])))

    async def stop(self) -> None:
        self._running = False
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._server is not None:
            await self._server.stop()
        if self._udp is not None:
            await self._udp.close()

    async def run_forever(self) -> None:
        await self.start()
        logging.getLogger("monitor").info(
            "Swarm Monitor (observer only) at http://localhost:%d", self.monitor_port)
        try:
            while True:
                await asyncio.sleep(3600)
        finally:
            await self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Passive ForeSight god-view monitor.")
    parser.add_argument("--port", type=int, default=8800)
    args = parser.parse_args()

    with open(os.path.join(CONFIG_DIR, "vehicles.json"), encoding="utf-8") as fh:
        vehicles = json.load(fh)["vehicles"]
    with open(os.path.join(CONFIG_DIR, "world.json"), encoding="utf-8") as fh:
        world = json.load(fh)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [monitor] %(message)s",
                        datefmt="%H:%M:%S")
    monitor = Monitor(vehicles, world, monitor_port=args.port)
    try:
        asyncio.run(monitor.run_forever())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
