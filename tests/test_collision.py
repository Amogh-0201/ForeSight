"""Unit tests for the forward collision warning module (collision.py).

Tests compute_collision_warnings across every meaningful scenario:
  - vehicle directly ahead, slower → warning
  - vehicle ahead, same speed / faster → no warning
  - vehicle too far → no warning
  - TTC above threshold → no warning
  - vehicle behind / beside → no warning (outside forward cone)
  - multiple vehicles ahead → sorted by urgency (lowest TTC first)
  - self-exclusion
  - result payload keys
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from blindspot import PeerMap
from collision import (
    COLLISION_FORWARD_CONE_DEG,
    COLLISION_MAX_DIST_M,
    COLLISION_TTC_THRESHOLD_S,
    compute_collision_warnings,
)

MY_LAT = 18.5220
MY_LNG = 73.8545
MY_ID = "AMB_05"
MY_HEADING = 0.0       # due north — makes geometry trivial
MY_SPEED = 80.0        # kmh

SLOW_SPEED = 45.0      # kmh — closing at 35 kmh = 9.72 m/s
FAST_SPEED = 100.0     # kmh — peer is faster, moving away

_EARTH_M = 111_200.0
_COS_LAT = math.cos(math.radians(MY_LAT))


def _north(dist_m: float) -> tuple[float, float]:
    """Position `dist_m` metres due north (directly ahead at heading=0)."""
    return MY_LAT + dist_m / _EARTH_M, MY_LNG


def _south(dist_m: float) -> tuple[float, float]:
    return MY_LAT - dist_m / _EARTH_M, MY_LNG


def _east(dist_m: float) -> tuple[float, float]:
    return MY_LAT, MY_LNG + dist_m / (_EARTH_M * _COS_LAT)


def _ttc(dist_m: float, my_spd: float, peer_spd: float) -> float:
    closing_ms = (my_spd - peer_spd) / 3.6
    return dist_m / closing_ms if closing_ms > 0 else float("inf")


def _pm(device_id: str, lat: float, lng: float,
        speed: float = SLOW_SPEED, heading: float = 0.0) -> PeerMap:
    pm = PeerMap()
    pm.update(device_id, lat, lng, speed, heading, 1000)
    return pm


class CollisionWarningBasicTest(unittest.TestCase):

    def test_slower_vehicle_ahead_triggers_warning(self):
        """Peer directly ahead, slower → TTC below threshold → warning."""
        # 20 m ahead, closing at 9.72 m/s → TTC ≈ 2.06 s < 4 s
        lat, lng = _north(20.0)
        pm = _pm("CAR_04", lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["vehicle_id"], "CAR_04")

    def test_same_speed_vehicle_ahead_no_warning(self):
        """Same speed → no closing speed → no collision risk."""
        lat, lng = _north(20.0)
        pm = _pm("CAR_04", lat, lng, speed=MY_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])

    def test_faster_vehicle_ahead_no_warning(self):
        """Peer faster than ego → peer is pulling away → no risk."""
        lat, lng = _north(20.0)
        pm = _pm("CAR_04", lat, lng, speed=FAST_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])

    def test_too_far_ahead_no_warning(self):
        """Peer beyond COLLISION_MAX_DIST_M → not considered."""
        lat, lng = _north(COLLISION_MAX_DIST_M + 5.0)
        pm = _pm("CAR_04", lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])

    def test_high_ttc_no_warning(self):
        """Within range but TTC above threshold → no warning."""
        # closing_ms = (80-45)/3.6 = 9.72. For TTC > 4 s: dist > 38.9 m.
        dist = COLLISION_TTC_THRESHOLD_S * (MY_SPEED - SLOW_SPEED) / 3.6 + 5.0
        lat, lng = _north(dist)
        pm = _pm("CAR_04", lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])

    def test_vehicle_directly_behind_no_warning(self):
        """Peer behind ego (south) → not in forward cone."""
        lat, lng = _south(20.0)
        pm = _pm("CAR_04", lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])

    def test_vehicle_to_the_side_no_warning(self):
        """Peer due east (perpendicular) → outside ±30° forward cone."""
        lat, lng = _east(20.0)
        pm = _pm("CAR_04", lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])

    def test_empty_map_no_warning(self):
        result = compute_collision_warnings(
            PeerMap(), MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED
        )
        self.assertEqual(result, [])

    def test_self_not_warned(self):
        """Vehicle's own id in the map must not trigger a warning."""
        lat, lng = _north(10.0)
        pm = _pm(MY_ID, lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])


class CollisionWarningPayloadTest(unittest.TestCase):

    def _warn_one(self) -> dict:
        lat, lng = _north(20.0)
        pm = _pm("CAR_04", lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(len(result), 1)
        return result[0]

    def test_result_has_required_keys(self):
        w = self._warn_one()
        for key in ("vehicle_id", "distance_m", "ttc_s", "closing_speed_kmh"):
            self.assertIn(key, w)

    def test_distance_is_positive(self):
        self.assertGreater(self._warn_one()["distance_m"], 0.0)

    def test_ttc_is_positive(self):
        self.assertGreater(self._warn_one()["ttc_s"], 0.0)

    def test_ttc_is_below_threshold(self):
        self.assertLess(self._warn_one()["ttc_s"], COLLISION_TTC_THRESHOLD_S)

    def test_closing_speed_is_positive(self):
        self.assertGreater(self._warn_one()["closing_speed_kmh"], 0.0)

    def test_ttc_matches_distance_and_closing_speed(self):
        w = self._warn_one()
        closing_ms = w["closing_speed_kmh"] / 3.6
        expected_ttc = w["distance_m"] / closing_ms
        self.assertAlmostEqual(w["ttc_s"], round(expected_ttc, 2), places=1)


class CollisionWarningMultipleTest(unittest.TestCase):

    def test_sorted_by_ttc_ascending(self):
        """Multiple vehicles ahead — lowest TTC (most urgent) must be first."""
        pm = PeerMap()
        # Near vehicle: 10 m ahead → TTC ≈ 1.03 s
        lat1, lng1 = _north(10.0)
        pm.update("CAR_04", lat1, lng1, SLOW_SPEED, 0.0, 1000)
        # Farther vehicle: 30 m ahead → TTC ≈ 3.09 s (still below 4 s)
        lat2, lng2 = _north(30.0)
        pm.update("CAR_03", lat2, lng2, SLOW_SPEED, 0.0, 1000)

        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["vehicle_id"], "CAR_04")   # closer = lower TTC = first
        self.assertLessEqual(result[0]["ttc_s"], result[1]["ttc_s"])

    def test_only_vehicles_in_forward_cone_included(self):
        """Vehicles beside or behind ego must not appear even if within range."""
        pm = PeerMap()
        lat_ahead, lng_ahead = _north(20.0)
        pm.update("CAR_04", lat_ahead, lng_ahead, SLOW_SPEED, 0.0, 1000)
        lat_side, lng_side = _east(20.0)
        pm.update("CAR_03", lat_side, lng_side, SLOW_SPEED, 0.0, 1000)

        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        ids = [w["vehicle_id"] for w in result]
        self.assertIn("CAR_04", ids)
        self.assertNotIn("CAR_03", ids)

    def test_just_at_ttc_threshold_excluded(self):
        """TTC above threshold must NOT trigger."""
        closing_ms = (MY_SPEED - SLOW_SPEED) / 3.6
        dist = COLLISION_TTC_THRESHOLD_S * closing_ms + 1.0  # clearly above threshold
        lat, lng = _north(dist)
        pm = _pm("CAR_04", lat, lng, speed=SLOW_SPEED)
        result = compute_collision_warnings(pm, MY_ID, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
