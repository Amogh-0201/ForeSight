"""M1 acceptance test — reporter-set consensus.

Spec M1 acceptance: feed 3 reporters for one grid_id and assert the object
goes PENDING -> PENDING -> CONFIRMED at the threshold, and that a duplicate
reporter does not increment the count.

Reporters arrive as unified V2V packets: a pothole report is a packet with
``sensors.pothole_detected`` set, anchored at the sender's ``telemetry``
position, which the engine hashes to the grid cell.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from consensus import ConsensusEngine
from protocol import STATE_CONFIRMED, STATE_PENDING, make_v2v_packet
from spatial import LocalHazardMap, grid_id

LAT, LNG = 18.5205, 73.8525
GID = grid_id(LAT, LNG)


def rx(device_id, ts, impact_gz=3.0):
    """A received pothole report from `device_id`, anchored at (LAT, LNG)."""
    return make_v2v_packet(
        device_id=device_id,
        timestamp=ts,
        lat=LAT,
        lng=LNG,
        speed_kmh=45.0,
        heading_deg=90.0,
        alert_level=1,
        pothole_detected=True,
        impact_gz=impact_gz,
    )


class ConsensusThresholdTest(unittest.TestCase):
    def setUp(self):
        self.map = LocalHazardMap()
        # self_id is an outside observer so all three reports are "other" vehicles.
        self.engine = ConsensusEngine(self.map, self_id="OBSERVER", threshold=3)

    def test_three_distinct_reporters_confirm_at_threshold(self):
        # Reporter 1 -> PENDING (1/3)
        self.engine.on_received(rx("R1", 1000), now_ms=1000)
        hz = self.map.get(GID)
        self.assertEqual(len(hz["reporters"]), 1)
        self.assertEqual(hz["state"], STATE_PENDING)

        # Reporter 2 -> still PENDING (2/3)
        self.engine.on_received(rx("R2", 1100), now_ms=1100)
        self.assertEqual(len(hz["reporters"]), 2)
        self.assertEqual(hz["state"], STATE_PENDING)

        # Duplicate of R2 -> count unchanged, still PENDING (dedup)
        self.engine.on_received(rx("R2", 1150), now_ms=1150)
        self.assertEqual(len(hz["reporters"]), 2)
        self.assertEqual(hz["state"], STATE_PENDING)

        # Reporter 3 -> CONFIRMED (3/3)
        self.engine.on_received(rx("R3", 1200), now_ms=1200)
        self.assertEqual(len(hz["reporters"]), 3)
        self.assertEqual(hz["state"], STATE_CONFIRMED)

    def test_local_validation_returns_broadcast_packet(self):
        pkt = self.engine.on_local_validation(
            LAT, LNG, 3.0, speed_kmh=45.0, heading_deg=90.0, now_ms=500
        )
        self.assertEqual(pkt["device_id"], "OBSERVER")
        self.assertTrue(pkt["sensors"]["pothole_detected"])
        self.assertEqual(grid_id(pkt["telemetry"]["latitude"],
                                 pkt["telemetry"]["longitude"]), GID)
        hz = self.map.get(GID)
        self.assertIn("OBSERVER", hz["reporters"])
        self.assertEqual(hz["state"], STATE_PENDING)

    def test_own_echo_does_not_double_count(self):
        self.engine.on_local_validation(
            LAT, LNG, 3.0, speed_kmh=45.0, heading_deg=90.0, now_ms=500
        )
        # Our own report echoed back over UDP must be ignored.
        self.engine.on_received(rx("OBSERVER", 600), now_ms=600)
        self.assertEqual(len(self.map.get(GID)["reporters"]), 1)

    def test_non_pothole_packet_is_ignored(self):
        # A plain telemetry packet (no pothole flag) never creates a hazard.
        idle = make_v2v_packet("R9", 700, LAT, LNG, 45.0, 90.0)
        self.engine.on_received(idle, now_ms=700)
        self.assertNotIn(GID, self.map)

    def test_severity_takes_the_max_report(self):
        self.engine.on_received(rx("R1", 1000, impact_gz=2.0), now_ms=1000)  # sev 2
        self.engine.on_received(rx("R2", 1100, impact_gz=4.0), now_ms=1100)  # sev 4
        self.assertEqual(self.map.get(GID)["severity"], 4)

    def test_ttl_sweep_drops_only_stale_hazards(self):
        self.engine.on_received(rx("R1", 1000), now_ms=1000)
        # Fresh: nothing dropped.
        self.assertEqual(self.engine.sweep_expired(now_ms=2000), [])
        self.assertIn(GID, self.map)
        # Well past TTL: dropped (self-healing).
        dropped = self.engine.sweep_expired(now_ms=1000 + 10**9)
        self.assertEqual(dropped, [GID])
        self.assertNotIn(GID, self.map)


if __name__ == "__main__":
    unittest.main(verbosity=2)
