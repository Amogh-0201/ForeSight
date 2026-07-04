"""M7 tests — passive swarm monitor.

Verifies the god-view aggregation and the full subscribe -> aggregate -> serve
pipeline, plus that monitor.html is fully offline. The monitor is a pure
observer; these tests never make it transmit.
"""

import asyncio
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "monitor"))

import websockets

from dashboard_server import DashboardServer
from monitor import Monitor
from spatial import grid_id

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config")
MONITOR_DIR = os.path.join(os.path.dirname(__file__), "..", "monitor")
GID = grid_id(18.5205, 73.8525)


def load(name):
    with open(os.path.join(CONFIG, name), encoding="utf-8") as fh:
        return json.load(fh)


WORLD = load("world.json")


def veh_snapshot(vid, lat, state, count, warning=None):
    return {
        "vehicle_id": vid, "vehicle_type": "PASSENGER", "now_ms": 1,
        "position": {"lat": lat, "lng": 73.852, "heading": 45.0},
        "warning": warning,
        "hazards": [{
            "grid_id": GID, "lat": 18.5205, "lng": 73.8525, "hazard_type": "POTHOLE",
            "state": state, "reporter_count": count, "severity": 3, "reporters": [],
        }],
        "packet_log": [], "road": WORLD["road"], "bounds": WORLD["bounds"], "threshold": 3,
    }


class AggregationTest(unittest.TestCase):
    def test_merges_hazards_confirmed_wins_and_max_reporters(self):
        mon = Monitor([], WORLD)
        mon._latest = {
            "V1": veh_snapshot("V1", 18.520, "PENDING", 2),
            "V2": veh_snapshot("V2", 18.521, "CONFIRMED", 3, warning={"distance_m": 40, "hazard_type": "POTHOLE", "grid_id": GID}),
        }
        snap = mon.snapshot()
        self.assertTrue(snap["observer"])
        self.assertEqual({v["id"] for v in snap["vehicles"]}, {"V1", "V2"})
        self.assertEqual(len(snap["hazards"]), 1)
        hz = snap["hazards"][0]
        self.assertEqual(hz["state"], "CONFIRMED")       # confirmed anywhere -> confirmed
        self.assertEqual(hz["reporter_count"], 3)         # max across vehicles
        # A vehicle warning is surfaced.
        self.assertTrue(any(v["warning"] for v in snap["vehicles"]))


class OfflineMonitorHtmlTest(unittest.TestCase):
    def test_monitor_html_is_offline(self):
        with open(os.path.join(MONITOR_DIR, "monitor.html"), encoding="utf-8") as fh:
            text = fh.read().lower()
        for token in ("http://", "https://", "//cdn", "googleapis", "unpkg", "jsdelivr", "integrity="):
            self.assertNotIn(token, text, f"monitor.html references external asset: {token!r}")


class MonitorPipelineTest(unittest.TestCase):
    D1, D2, MON = 8781, 8782, 8783

    def test_monitor_aggregates_two_live_dashboards(self):
        async def scenario():
            d1 = DashboardServer(lambda: veh_snapshot("V1", 18.520, "PENDING", 2), self.D1, "<html>v1</html>", interval_s=0.05)
            d2 = DashboardServer(lambda: veh_snapshot("V2", 18.521, "CONFIRMED", 3), self.D2, "<html>v2</html>", interval_s=0.05)
            await d1.start()
            await d2.start()
            monitor = Monitor(
                [{"id": "V1", "dash_port": self.D1}, {"id": "V2", "dash_port": self.D2}],
                WORLD, monitor_port=self.MON,
            )
            await monitor.start()
            try:
                async with websockets.connect(f"ws://localhost:{self.MON}") as ws:
                    agg = None
                    for _ in range(60):
                        agg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
                        if len(agg["vehicles"]) == 2 and agg["hazards"]:
                            break
                        await asyncio.sleep(0.05)
                    return agg
            finally:
                await monitor.stop()
                await d1.stop()
                await d2.stop()

        agg = asyncio.run(scenario())
        self.assertEqual({v["id"] for v in agg["vehicles"]}, {"V1", "V2"})
        self.assertEqual(len(agg["hazards"]), 1)
        self.assertEqual(agg["hazards"][0]["state"], "CONFIRMED")
        self.assertEqual(agg["hazards"][0]["reporter_count"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
