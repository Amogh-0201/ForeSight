"""Unit tests for speed_alert.py.

Tests cover: speed_tier(), compute_high_speed_vehicles() filtering by speed
threshold, distance range, self-exclusion, result structure, and sorting.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from blindspot import PeerMap
from speed_alert import (
    ALERT_RANGE_M,
    HIGH_SPEED_CRIT_KMH,
    HIGH_SPEED_WARN_KMH,
    TIER_CRITICAL,
    TIER_WARNING,
    compute_high_speed_vehicles,
    speed_tier,
)

MY_LAT = 18.5220
MY_LNG = 73.8545
MY_ID = "EGO_01"

_EARTH_M = 111_200.0
_COS_LAT = math.cos(math.radians(MY_LAT))


def _peer_at(dist_m: float) -> tuple[float, float]:
    """Position `dist_m` metres north of MY position."""
    return MY_LAT + dist_m / _EARTH_M, MY_LNG


def _peer_map(*entries) -> PeerMap:
    """Build a PeerMap from (device_id, lat, lng, speed_kmh) tuples."""
    pm = PeerMap()
    for device_id, lat, lng, speed in entries:
        pm.update(device_id, lat, lng, speed, 0.0, 1000)
    return pm


# ---------------------------------------------------------------------------
# speed_tier()
# ---------------------------------------------------------------------------

class SpeedTierTest(unittest.TestCase):

    def test_below_warn_returns_none(self):
        self.assertIsNone(speed_tier(HIGH_SPEED_WARN_KMH - 1))

    def test_exactly_warn_threshold(self):
        self.assertEqual(speed_tier(HIGH_SPEED_WARN_KMH), TIER_WARNING)

    def test_between_warn_and_crit(self):
        mid = (HIGH_SPEED_WARN_KMH + HIGH_SPEED_CRIT_KMH) / 2
        self.assertEqual(speed_tier(mid), TIER_WARNING)

    def test_exactly_crit_threshold(self):
        self.assertEqual(speed_tier(HIGH_SPEED_CRIT_KMH), TIER_CRITICAL)

    def test_above_crit(self):
        self.assertEqual(speed_tier(HIGH_SPEED_CRIT_KMH + 50), TIER_CRITICAL)

    def test_zero_speed_returns_none(self):
        self.assertIsNone(speed_tier(0.0))

    def test_custom_thresholds(self):
        self.assertEqual(speed_tier(80, warn_kmh=60, crit_kmh=120), TIER_WARNING)
        self.assertEqual(speed_tier(130, warn_kmh=60, crit_kmh=120), TIER_CRITICAL)
        self.assertIsNone(speed_tier(50, warn_kmh=60, crit_kmh=120))


# ---------------------------------------------------------------------------
# compute_high_speed_vehicles() — basic filtering
# ---------------------------------------------------------------------------

class ComputeHighSpeedTest(unittest.TestCase):

    def test_empty_peer_map_returns_empty(self):
        result = compute_high_speed_vehicles(PeerMap(), MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(result, [])

    def test_slow_peer_not_flagged(self):
        plat, plng = _peer_at(50.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_WARN_KMH - 1))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(result, [])

    def test_warning_speed_flagged(self):
        plat, plng = _peer_at(50.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_WARN_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["tier"], TIER_WARNING)

    def test_critical_speed_flagged(self):
        plat, plng = _peer_at(50.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_CRIT_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["tier"], TIER_CRITICAL)

    def test_self_never_flagged(self):
        plat, plng = _peer_at(50.0)
        pm = PeerMap()
        pm.update(MY_ID, plat, plng, HIGH_SPEED_CRIT_KMH, 0.0, 1000)
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(result, [])

    def test_peer_beyond_range_not_flagged(self):
        plat, plng = _peer_at(ALERT_RANGE_M + 10.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_CRIT_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(result, [])

    def test_peer_exactly_at_range_boundary_flagged(self):
        plat, plng = _peer_at(ALERT_RANGE_M - 1.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_WARN_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(len(result), 1)


# ---------------------------------------------------------------------------
# Result structure
# ---------------------------------------------------------------------------

class ResultStructureTest(unittest.TestCase):

    def test_result_has_required_keys(self):
        plat, plng = _peer_at(50.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_WARN_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(len(result), 1)
        for key in ("vehicle_id", "speed_kmh", "distance_m", "tier"):
            self.assertIn(key, result[0])

    def test_vehicle_id_matches(self):
        plat, plng = _peer_at(50.0)
        pm = _peer_map(("FAST_CAR", plat, plng, HIGH_SPEED_CRIT_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(result[0]["vehicle_id"], "FAST_CAR")

    def test_distance_is_positive(self):
        plat, plng = _peer_at(80.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_WARN_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertGreater(result[0]["distance_m"], 0.0)

    def test_speed_rounded(self):
        plat, plng = _peer_at(50.0)
        pm = _peer_map(("CAR_02", plat, plng, 102.3456))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(result[0]["speed_kmh"], 102.3)


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------

class SortingTest(unittest.TestCase):

    def test_sorted_by_speed_descending(self):
        p1lat, p1lng = _peer_at(30.0)
        p2lat, p2lng = _peer_at(60.0)
        p3lat, p3lng = _peer_at(90.0)
        pm = _peer_map(
            ("CAR_A", p1lat, p1lng, HIGH_SPEED_WARN_KMH + 5),
            ("CAR_B", p2lat, p2lng, HIGH_SPEED_CRIT_KMH + 20),
            ("CAR_C", p3lat, p3lng, HIGH_SPEED_WARN_KMH + 30),
        )
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        speeds = [v["speed_kmh"] for v in result]
        self.assertEqual(speeds, sorted(speeds, reverse=True))

    def test_fastest_first_in_result(self):
        p1lat, p1lng = _peer_at(40.0)
        p2lat, p2lng = _peer_at(80.0)
        pm = _peer_map(
            ("SLOW", p1lat, p1lng, HIGH_SPEED_WARN_KMH),
            ("FAST", p2lat, p2lng, HIGH_SPEED_CRIT_KMH + 10),
        )
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        self.assertEqual(result[0]["vehicle_id"], "FAST")


# ---------------------------------------------------------------------------
# Custom thresholds
# ---------------------------------------------------------------------------

class CustomThresholdTest(unittest.TestCase):

    def test_custom_warn_threshold(self):
        plat, plng = _peer_at(50.0)
        pm = _peer_map(("CAR_02", plat, plng, 80.0))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG, warn_kmh=70.0, crit_kmh=120.0)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["tier"], TIER_WARNING)

    def test_custom_range(self):
        plat, plng = _peer_at(100.0)
        pm = _peer_map(("CAR_02", plat, plng, HIGH_SPEED_CRIT_KMH))
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG, range_m=50.0)
        self.assertEqual(result, [])

    def test_multiple_peers_mixed_speeds(self):
        p1lat, p1lng = _peer_at(20.0)
        p2lat, p2lng = _peer_at(40.0)
        p3lat, p3lng = _peer_at(60.0)
        pm = _peer_map(
            ("SLOW", p1lat, p1lng, 60.0),
            ("WARN", p2lat, p2lng, HIGH_SPEED_WARN_KMH + 10),
            ("CRIT", p3lat, p3lng, HIGH_SPEED_CRIT_KMH + 5),
        )
        result = compute_high_speed_vehicles(pm, MY_ID, MY_LAT, MY_LNG)
        ids = [v["vehicle_id"] for v in result]
        self.assertNotIn("SLOW", ids)
        self.assertIn("WARN", ids)
        self.assertIn("CRIT", ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
