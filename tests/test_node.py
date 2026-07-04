"""M4 acceptance test — single node end-to-end (headless).

Spec M4 acceptance: run ONE vehicle over world.json; it validates 2 potholes
locally, broadcasts 2 packets, and its local map shows 2 PENDING hazards.

Runs on the in-memory transport at a high time factor so the ~100 s drive
completes in a couple of wall-clock seconds, deterministically.
"""

import asyncio
import json
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from node import Motion, Clock, VehicleNode
from protocol import STATE_PENDING
from spatial import grid_id
from transport import InMemoryBus, InMemoryTransport

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config")


def load(name):
    with open(os.path.join(CONFIG, name), encoding="utf-8") as fh:
        return json.load(fh)


class MotionTest(unittest.TestCase):
    def test_sits_at_start_until_offset_then_advances(self):
        clock = Clock(1.0)
        road = [[18.5185, 73.8505], [18.5260, 73.8580]]
        m = Motion(road, speed_kmh=40, clock=clock, start_offset_s=5)
        # Before the offset: parked at the road start.
        lat, lng, _ = m.state_at(0)
        self.assertAlmostEqual(lat, 18.5185, places=6)
        self.assertAlmostEqual(lng, 73.8505, places=6)
        self.assertFalse(m.finished_at(4_000))
        # 10 s in (5 s moving at 40 km/h ~= 11.1 m/s ~= 55 m) -> past the start.
        lat2, _, _ = m.state_at(10_000)
        self.assertGreater(lat2, 18.5185)
        # Way past the end -> clamped as finished.
        self.assertTrue(m.finished_at(10_000_000))


class SingleNodeTest(unittest.TestCase):
    def test_one_vehicle_validates_two_potholes(self):
        world = load("world.json")
        vehicles = load("vehicles.json")
        truck = vehicles["vehicles"][0]  # TRUCK_01

        bus = InMemoryBus()
        transport = InMemoryTransport(bus)
        node = VehicleNode(
            truck, world, transport,
            time_factor=40.0, rng=random.Random(1),
        )
        asyncio.run(node.run(grace_ms=1000))

        # Exactly the two real potholes validated; shadow + bump rejected.
        self.assertEqual(node.fusion.validated_count, 2)
        self.assertEqual(node.fusion.rejected_count, 2)

        # Two pothole-detection packets broadcast (one per local validation).
        # bus.delivered also contains ALERT_IDLE telemetry heartbeats from the
        # periodic telemetry loop; filter those out for this count.
        import protocol as _p
        hazard_pkts = [raw for raw in bus.delivered
                       if _p.parse(raw)["system_alert_level"] > _p.ALERT_IDLE]
        self.assertEqual(node.broadcast_count, 2)
        self.assertEqual(len(hazard_pkts), 2)

        # Local map holds exactly the two potholes, both PENDING (only self has
        # reported them -- consensus needs 3 distinct reporters).
        self.assertEqual(len(node.hazard_map), 2)
        for hz in node.hazard_map.values():
            self.assertEqual(hz["state"], STATE_PENDING)
            self.assertEqual(hz["reporters"], {"TRUCK_01"})
            self.assertEqual(hz["hazard_type"], "POTHOLE")

        # The two cells are POTHOLE_A and POTHOLE_B (jitter stays within cell).
        expected = {
            grid_id(18.5205, 73.8525),
            grid_id(18.5246, 73.8566),
        }
        self.assertEqual({hz["grid_id"] for hz in node.hazard_map.values()}, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
