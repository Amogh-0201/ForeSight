"""Unit tests for blindspot.py utility components.

Covers lateral_offset and PeerMap which are still used by collision
detection and trajectory forecasting. Blind spot detection has been
replaced by high-speed vehicle detection (see test_speed_alert.py).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from blindspot import PEER_TTL_MS, PeerMap, lateral_offset

import math

MY_LAT = 18.5220
MY_LNG = 73.8545
MY_HEADING = 0.0

_COS_LAT = math.cos(math.radians(MY_LAT))
_EARTH_M = 111_200.0


class LateralOffsetTest(unittest.TestCase):

    def test_zero_offset_is_identity(self):
        lat, lng = lateral_offset(MY_LAT, MY_LNG, 0.0, 0.0)
        self.assertAlmostEqual(lat, MY_LAT, places=7)
        self.assertAlmostEqual(lng, MY_LNG, places=7)

    def test_positive_offset_moves_right(self):
        """With heading=0 (north), positive offset shifts east."""
        lat, lng = lateral_offset(MY_LAT, MY_LNG, 0.0, 3.5)
        self.assertAlmostEqual(lat, MY_LAT, places=5)
        self.assertGreater(lng, MY_LNG)

    def test_negative_offset_moves_left(self):
        """With heading=0 (north), negative offset shifts west."""
        lat, lng = lateral_offset(MY_LAT, MY_LNG, 0.0, -3.5)
        self.assertAlmostEqual(lat, MY_LAT, places=5)
        self.assertLess(lng, MY_LNG)

    def test_offset_magnitude(self):
        """A 10 m offset should shift roughly 10 m."""
        from spatial import haversine_m
        lat, lng = lateral_offset(MY_LAT, MY_LNG, 0.0, 10.0)
        dist = haversine_m(MY_LAT, MY_LNG, lat, lng)
        self.assertAlmostEqual(dist, 10.0, delta=0.1)


class PeerMapTest(unittest.TestCase):

    def _map_with_one(self, now_ms: int = 1000) -> PeerMap:
        pm = PeerMap()
        pm.update("CAR_02", MY_LAT - 0.001, MY_LNG, 45.0, 0.0, now_ms)
        return pm

    def test_update_and_len(self):
        pm = self._map_with_one()
        self.assertEqual(len(pm), 1)

    def test_update_overwrites_same_id(self):
        pm = PeerMap()
        pm.update("CAR_02", MY_LAT, MY_LNG, 45.0, 0.0, 1000)
        pm.update("CAR_02", MY_LAT + 0.001, MY_LNG, 45.0, 0.0, 2000)
        self.assertEqual(len(pm), 1)
        entry = next(pm.entries())
        self.assertAlmostEqual(entry["lat"], MY_LAT + 0.001, places=5)

    def test_two_distinct_peers(self):
        pm = PeerMap()
        pm.update("CAR_02", MY_LAT - 0.001, MY_LNG, 45.0, 0.0, 1000)
        pm.update("CAR_03", MY_LAT - 0.002, MY_LNG, 45.0, 0.0, 1000)
        self.assertEqual(len(pm), 2)

    def test_sweep_removes_stale(self):
        pm = self._map_with_one(now_ms=1000)
        removed = pm.sweep_expired(1000 + PEER_TTL_MS + 1)
        self.assertEqual(removed, ["CAR_02"])
        self.assertEqual(len(pm), 0)

    def test_sweep_keeps_fresh(self):
        pm = self._map_with_one(now_ms=1000)
        removed = pm.sweep_expired(1000 + PEER_TTL_MS - 1)
        self.assertEqual(removed, [])
        self.assertEqual(len(pm), 1)

    def test_sweep_empty_map_is_safe(self):
        pm = PeerMap()
        self.assertEqual(pm.sweep_expired(99999), [])

    def test_entries_iterator(self):
        pm = self._map_with_one()
        entries = list(pm.entries())
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["device_id"], "CAR_02")


if __name__ == "__main__":
    unittest.main(verbosity=2)
