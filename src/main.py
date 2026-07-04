"""ForeSight V2V — entrypoint that launches ONE vehicle node.

    python src/main.py --vehicle TRUCK_01
    python src/main.py --vehicle CAR_04 --time-factor 5 --duration 40

Loads the shared world + vehicle config, wires a real UDP broadcast transport,
and runs the node. `run_demo.py` spawns four of these, one per vehicle.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from node import VehicleNode
from protocol import UDP_PORT
from transport import UdpBroadcastTransport

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "config")
DASHBOARD_HTML = os.path.join(os.path.dirname(__file__), "..", "web", "dashboard.html")


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_dashboard_html() -> str:
    with open(DASHBOARD_HTML, "r", encoding="utf-8") as fh:
        return fh.read()


def find_vehicle(vehicles: dict, vehicle_id: str) -> dict:
    for v in vehicles["vehicles"]:
        if v["id"] == vehicle_id:
            return v
    raise SystemExit(f"unknown vehicle id: {vehicle_id!r}")


def subnet_broadcast_addr() -> str:
    """Best-effort subnet broadcast address for the active interface (a /24 .255).

    Used by --lan so vehicles on separate laptops reach each other. The UDP
    connect() below transmits nothing -- it only lets the OS pick the outbound
    interface -- so this needs no internet at runtime.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 1))
        ip = sock.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    finally:
        sock.close()
    return ip.rsplit(".", 1)[0] + ".255"


async def run(args) -> None:
    world = load_json(os.path.join(CONFIG_DIR, "world.json"))
    vehicles = load_json(os.path.join(CONFIG_DIR, "vehicles.json"))
    vehicle = find_vehicle(vehicles, args.vehicle)

    # Synchronised start: run_demo passes a shared wall-clock instant so all four
    # processes begin their sim clocks together (otherwise launch skew, magnified
    # by time_factor, would desync the staggered choreography).
    if args.start_at:
        delay = args.start_at - time.time()
        if delay > 0:
            await asyncio.sleep(delay)

    # --lan derives the subnet broadcast address unless one was given explicitly.
    broadcast_addr = args.broadcast_addr
    if args.lan and broadcast_addr == "255.255.255.255":
        broadcast_addr = subnet_broadcast_addr()
        logging.getLogger(f"veh.{vehicle['id']}").info("LAN mode: broadcasting to %s", broadcast_addr)

    transport = UdpBroadcastTransport(port=args.port, broadcast_addr=broadcast_addr)
    node = VehicleNode(
        vehicle,
        world,
        transport,
        time_factor=args.time_factor,
        rng=random.Random(hash(vehicle["id"]) & 0xFFFFFFFF),
    )
    max_sim_ms = int(args.duration * 1000) if args.duration else None
    dash_port = None if args.no_dashboard else vehicle["dash_port"]
    dash_html = None if args.no_dashboard else load_dashboard_html()
    await node.run(max_sim_ms=max_sim_ms, dashboard_port=dash_port, dashboard_html=dash_html)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch one ForeSight vehicle node.")
    parser.add_argument("--vehicle", required=True, help="vehicle id from vehicles.json")
    parser.add_argument("--time-factor", type=float, default=1.0,
                        help="simulation speed multiplier (1.0 = real time)")
    parser.add_argument("--duration", type=float, default=None,
                        help="max sim seconds to run (default: until route finished)")
    parser.add_argument("--port", type=int, default=UDP_PORT)
    parser.add_argument("--broadcast-addr", default="255.255.255.255",
                        help="explicit broadcast address (e.g. 192.168.1.255) for multi-laptop LAN runs")
    parser.add_argument("--lan", action="store_true",
                        help="run across laptops on the same LAN (auto-derive the subnet broadcast address)")
    parser.add_argument("--start-at", type=float, default=None,
                        help="wall-clock epoch (time.time()) to begin, for synchronised multi-process launch")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="run headless without the WebSocket dashboard")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
