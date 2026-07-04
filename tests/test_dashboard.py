"""M6 tests — per-node dashboard.

Covers the pieces that make the visual acceptance ("watch cars move, hazards go
amber->red, warning banner fire, all offline") verifiable without a browser:

  * snapshot() produces correct structured state (pending count, confirmed, warning),
  * dashboard.html is fully offline (no external requests),
  * DashboardServer serves the HTML over HTTP and streams snapshots over WS,
  * a live single node actually pushes evolving state to a WebSocket client.
"""

import asyncio
import json
import os
import random
import sys
import unittest
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import websockets

import protocol
from dashboard_server import DashboardServer
from node import VehicleNode
from protocol import STATE_CONFIRMED, STATE_PENDING, make_v2v_packet
from spatial import grid_id
from transport import InMemoryBus, InMemoryTransport

WEB = os.path.join(os.path.dirname(__file__), "..", "web")
CONFIG = os.path.join(os.path.dirname(__file__), "..", "config")

LAT, LNG = 18.5205, 73.8525
GID = grid_id(LAT, LNG)


def rx(device_id, ts):
    """A received pothole report from `device_id`, anchored at (LAT, LNG)."""
    return make_v2v_packet(
        device_id=device_id, timestamp=ts, lat=LAT, lng=LNG,
        speed_kmh=45.0, heading_deg=90.0, alert_level=1,
        pothole_detected=True, impact_gz=3.0,
    )


def load(name):
    with open(os.path.join(CONFIG, name), encoding="utf-8") as fh:
        return json.load(fh)


def make_node(vehicle_id="TRUCK_01", time_factor=1.0):
    world = load("world.json")
    vehicle = next(v for v in load("vehicles.json")["vehicles"] if v["id"] == vehicle_id)
    return VehicleNode(
        vehicle, world, InMemoryTransport(InMemoryBus()),
        time_factor=time_factor, rng=random.Random(1),
    )


class SnapshotTest(unittest.TestCase):
    def test_snapshot_reflects_pending_confirmed_and_warning(self):
        node = make_node()
        now = 1000
        # Two outside reporters -> PENDING (2/3).
        node.consensus.on_received(rx("R1", now), now)
        node.consensus.on_received(rx("R2", now), now)
        snap = node.snapshot()

        self.assertEqual(snap["vehicle_id"], "TRUCK_01")
        self.assertEqual(snap["threshold"], protocol.CONSENSUS_THRESHOLD)
        self.assertIn("road", snap)
        self.assertIn("bounds", snap)
        hz = next(h for h in snap["hazards"] if h["grid_id"] == GID)
        self.assertEqual(hz["state"], STATE_PENDING)
        self.assertEqual(hz["reporter_count"], 2)

        # Third distinct reporter -> CONFIRMED.
        node.consensus.on_received(rx("R3", now), now)
        hz = next(h for h in node.snapshot()["hazards"] if h["grid_id"] == GID)
        self.assertEqual(hz["state"], STATE_CONFIRMED)
        self.assertEqual(hz["reporter_count"], 3)

        # Warning surfaces in the snapshot.
        node.warning = {"distance_m": 80.0, "hazard_type": "POTHOLE", "grid_id": GID}
        self.assertEqual(node.snapshot()["warning"]["distance_m"], 80.0)

    def test_snapshot_is_json_serialisable(self):
        node = make_node()
        json.dumps(node.snapshot())  # must not raise (no sets, etc.)


class OfflineAssetTest(unittest.TestCase):
    FORBIDDEN = ("http://", "https://", "//cdn", "googleapis", "unpkg",
                 "jsdelivr", "integrity=", "cloudflare")

    def _assert_offline(self, path):
        with open(path, encoding="utf-8") as fh:
            text = fh.read().lower()
        for token in self.FORBIDDEN:
            self.assertNotIn(token, text, f"{os.path.basename(path)} references external asset: {token!r}")

    def test_dashboard_html_is_offline(self):
        self._assert_offline(os.path.join(WEB, "dashboard.html"))


class DashboardServerTest(unittest.TestCase):
    PORT = 8795

    def test_http_serves_html_and_ws_streams_snapshots(self):
        html = "<html><body>ForeSight_MARKER</body></html>"
        snap = {"vehicle_id": "CAR_09", "hazards": [], "now_ms": 1}

        async def scenario():
            server = DashboardServer(lambda: snap, self.PORT, html, interval_s=0.05)
            await server.start()
            try:
                loop = asyncio.get_running_loop()
                body = await loop.run_in_executor(
                    None, lambda: urllib.request.urlopen(
                        f"http://localhost:{self.PORT}/", timeout=3).read().decode()
                )
                async with websockets.connect(f"ws://localhost:{self.PORT}") as ws:
                    first = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
                    second = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
                return body, first, second
            finally:
                await server.stop()

        body, first, second = asyncio.run(scenario())
        self.assertIn("ForeSight_MARKER", body)
        self.assertEqual(first["vehicle_id"], "CAR_09")
        self.assertEqual(second["vehicle_id"], "CAR_09")  # keeps streaming


class LiveDashboardTest(unittest.TestCase):
    PORT = 8796

    def test_single_node_streams_evolving_state(self):
        # Run the node fast so the ~100 s drive finishes in a couple seconds.
        node = make_node("TRUCK_01", time_factor=40.0)
        html = "<html>live</html>"

        async def scenario():
            node_task = asyncio.create_task(
                node.run(dashboard_port=self.PORT, dashboard_html=html, grace_ms=800)
            )
            await asyncio.sleep(0.4)  # let the server bind
            snaps = []
            try:
                async with websockets.connect(f"ws://localhost:{self.PORT}") as ws:
                    while not node_task.done():
                        try:
                            snaps.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=0.3)))
                        except asyncio.TimeoutError:
                            pass
                        except websockets.ConnectionClosed:
                            break
            finally:
                await node_task
            return snaps

        snaps = asyncio.run(scenario())

        self.assertGreater(len(snaps), 3, "expected multiple pushed snapshots")
        # The car moved: latitude changes across the run.
        lats = [s["position"]["lat"] for s in snaps]
        self.assertGreater(max(lats) - min(lats), 1e-4, "vehicle position never changed")
        # It validated potholes locally -> they appear (PENDING) with a packet feed.
        self.assertTrue(any(s["hazards"] for s in snaps), "no hazards ever appeared")
        self.assertTrue(any(s["packet_log"] for s in snaps), "packet feed never populated")
        final = snaps[-1]
        self.assertTrue(all(h["state"] == STATE_PENDING for h in final["hazards"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
