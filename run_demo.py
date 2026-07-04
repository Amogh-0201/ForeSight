"""ForeSight V2V — launch the full scripted 4-vehicle scenario.

Spawns one OS process per vehicle (`src/main.py`), each an independent peer that
talks only over UDP broadcast. There is no coordinator here -- run_demo just
starts the processes and waits; killing it does not stop the swarm from having
worked. Re-running is safe (sockets use SO_REUSEADDR).

    python run_demo.py                 # real time (good for recording)
    python run_demo.py --time-factor 10   # ~10x faster, for a quick headless check

Each vehicle logs to the shared console with a [veh.ID] tag.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(ROOT, "src", "main.py")
CONFIG_DIR = os.path.join(ROOT, "config")


def load_vehicles() -> list[dict]:
    with open(os.path.join(CONFIG_DIR, "vehicles.json"), encoding="utf-8") as fh:
        return json.load(fh)["vehicles"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the 4-vehicle ForeSight demo.")
    parser.add_argument("--time-factor", type=float, default=1.0,
                        help="simulation speed multiplier (1.0 = real time)")
    parser.add_argument("--duration", type=float, default=None,
                        help="max sim seconds per vehicle (default: until route done)")
    parser.add_argument("--lan", action="store_true",
                        help="run across laptops on the same LAN (subnet broadcast)")
    args = parser.parse_args()

    vehicles = load_vehicles()
    # Give every process a moment to spawn + import, then start together.
    start_at = time.time() + 2.0

    print("=" * 64)
    print("ForeSight V2V — launching swarm (no central server, UDP broadcast)")
    print(f"  vehicles: {', '.join(v['id'] for v in vehicles)}")
    print(f"  time factor: x{args.time_factor:g}")
    print("  dashboards (open in a browser, offline):")
    for v in vehicles:
        print(f"    {v['id']:<9} -> http://localhost:{v['dash_port']}")
    print("=" * 64)

    procs = []
    for v in vehicles:
        cmd = [
            sys.executable, MAIN,
            "--vehicle", v["id"],
            "--time-factor", str(args.time_factor),
            "--start-at", f"{start_at:.3f}",
        ]
        if args.duration:
            cmd += ["--duration", str(args.duration)]
        if args.lan:
            cmd += ["--lan"]
        procs.append((v["id"], subprocess.Popen(cmd)))

    try:
        for _id, p in procs:
            p.wait()
    except KeyboardInterrupt:
        print("\n[run_demo] stopping vehicles...")
        for _id, p in procs:
            p.terminate()
        for _id, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    print("[run_demo] all vehicles exited.")


if __name__ == "__main__":
    main()
