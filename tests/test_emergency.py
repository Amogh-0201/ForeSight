"""Unit tests for the emergency routing and lane clearance module (emergency.py).

Tests the three main components:
  - EmergencyMap: update, expiry, len
  - compute_emergency_alert: nearest ambulance within range
  - compute_lane_clearance: ambulance approaching from behind
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from emergency import (
    EmergencyMap,
    compute_emergency_alert,
    compute_lane_clearance,
    AMBULANCE_TTL_MS,
    EMERGENCY_LOOKAHEAD_M,
    LANE_CLEAR_LOOKBACK_M,
)

# Road runs roughly northeast ~45 deg. Use simple coordinates to make geometry
# easy to reason about.
MY_LAT = 18.5220
MY_LNG = 73.8545
MY_HEADING = 45.0      # NE
MY_SPEED = 45.0        # kmh

# An ambulance ~100 m directly behind (SW of vehicle, same road heading).
AMB_LAT = 18.5211      # slightly south-west of MY position
AMB_LNG = 73.8536
AMB_HEADING = 45.0     # same direction
AMB_SPEED = 80.0       # faster


class EmergencyMapTest(unittest.TestCase):

    def _map_with_one(self, now_ms=1000):
        em = EmergencyMap()
        em.update("AMB_05", AMB_LAT, AMB_LNG, AMB_SPEED, AMB_HEADING, now_ms)
        return em

    def test_update_and_len(self):
        em = self._map_with_one()
        self.assertEqual(len(em), 1)

    def test_update_overwrites_same_id(self):
        em = EmergencyMap()
        em.update("AMB_05", AMB_LAT, AMB_LNG, AMB_SPEED, AMB_HEADING, 1000)
        em.update("AMB_05", AMB_LAT + 0.001, AMB_LNG, AMB_SPEED, AMB_HEADING, 2000)
        self.assertEqual(len(em), 1)
        entry = next(em.entries())
        self.assertAlmostEqual(entry["lat"], AMB_LAT + 0.001, places=5)

    def test_two_distinct_ambulances(self):
        em = EmergencyMap()
        em.update("AMB_05", AMB_LAT, AMB_LNG, AMB_SPEED, AMB_HEADING, 1000)
        em.update("AMB_06", AMB_LAT - 0.01, AMB_LNG - 0.01, AMB_SPEED, AMB_HEADING, 1000)
        self.assertEqual(len(em), 2)

    def test_sweep_removes_stale(self):
        em = self._map_with_one(now_ms=1000)
        removed = em.sweep_expired(1000 + AMBULANCE_TTL_MS + 1)
        self.assertEqual(removed, ["AMB_05"])
        self.assertEqual(len(em), 0)

    def test_sweep_keeps_fresh(self):
        em = self._map_with_one(now_ms=1000)
        removed = em.sweep_expired(1000 + AMBULANCE_TTL_MS - 1)
        self.assertEqual(removed, [])
        self.assertEqual(len(em), 1)

    def test_sweep_empty_map_is_safe(self):
        em = EmergencyMap()
        self.assertEqual(em.sweep_expired(99999), [])


class ComputeEmergencyAlertTest(unittest.TestCase):

    def _em(self, lat=AMB_LAT, lng=AMB_LNG, speed=AMB_SPEED, heading=AMB_HEADING):
        em = EmergencyMap()
        em.update("AMB_05", lat, lng, speed, heading, now_ms=1000)
        return em

    def test_ambulance_within_range_triggers_alert(self):
        em = self._em()
        alert = compute_emergency_alert(em, MY_LAT, MY_LNG)
        self.assertIsNotNone(alert)
        self.assertEqual(alert["ambulance_id"], "AMB_05")
        self.assertLessEqual(alert["distance_m"], EMERGENCY_LOOKAHEAD_M)
        self.assertGreater(alert["distance_m"], 0)

    def test_ambulance_too_far_no_alert(self):
        # Place ambulance far away (> 300 m).
        em = self._em(lat=MY_LAT - 0.05, lng=MY_LNG - 0.05)
        alert = compute_emergency_alert(em, MY_LAT, MY_LNG)
        self.assertIsNone(alert)

    def test_empty_map_no_alert(self):
        alert = compute_emergency_alert(EmergencyMap(), MY_LAT, MY_LNG)
        self.assertIsNone(alert)

    def test_picks_closest_ambulance(self):
        em = EmergencyMap()
        em.update("AMB_05", AMB_LAT, AMB_LNG, AMB_SPEED, AMB_HEADING, 1000)
        # Second ambulance closer (almost same position as MY).
        em.update("AMB_06", MY_LAT - 0.0001, MY_LNG - 0.0001, AMB_SPEED, AMB_HEADING, 1000)
        alert = compute_emergency_alert(em, MY_LAT, MY_LNG)
        self.assertEqual(alert["ambulance_id"], "AMB_06")

    def test_alert_contains_required_keys(self):
        em = self._em()
        alert = compute_emergency_alert(em, MY_LAT, MY_LNG)
        for key in ("ambulance_id", "distance_m", "ambulance_speed_kmh"):
            self.assertIn(key, alert)


class ComputeLaneClearanceTest(unittest.TestCase):

    def _em(self, lat=AMB_LAT, lng=AMB_LNG, speed=AMB_SPEED, heading=AMB_HEADING):
        em = EmergencyMap()
        em.update("AMB_05", lat, lng, speed, heading, now_ms=1000)
        return em

    def test_approaching_ambulance_triggers_clearance(self):
        em = self._em()
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNotNone(lc)
        self.assertEqual(lc["ambulance_id"], "AMB_05")
        self.assertEqual(lc["instruction"], "CLEAR LANE")
        self.assertGreater(lc["distance_m"], 0)
        self.assertGreater(lc["eta_s"], 0)

    def test_ambulance_too_far_no_clearance(self):
        em = self._em(lat=MY_LAT - 0.05, lng=MY_LNG - 0.05)
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNone(lc)

    def test_ambulance_ahead_not_behind_no_clearance(self):
        # Place ambulance in front of vehicle (NE = same direction as heading).
        em = self._em(lat=MY_LAT + 0.001, lng=MY_LNG + 0.001)
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNone(lc)

    def test_ambulance_slower_no_clearance(self):
        # Ambulance behind but slower — will not overtake.
        em = self._em(speed=30.0)  # slower than MY_SPEED=45
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNone(lc)

    def test_ambulance_same_speed_no_clearance(self):
        em = self._em(speed=MY_SPEED)  # same speed, rel_speed=0
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNone(lc)

    def test_ambulance_opposite_direction_no_clearance(self):
        # Ambulance behind but heading SW (opposite direction = oncoming).
        em = self._em(heading=(MY_HEADING + 180.0) % 360.0)
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNone(lc)

    def test_empty_map_no_clearance(self):
        lc = compute_lane_clearance(EmergencyMap(), MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNone(lc)

    def test_eta_is_positive_and_reasonable(self):
        em = self._em()
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        self.assertIsNotNone(lc)
        # ETA = distance / relative_speed. Relative speed = (80-45)/3.6 ≈ 9.7 m/s.
        # Distance ≈ 100-150 m. ETA ≈ 10-16 s. Must be > 0.
        self.assertGreater(lc["eta_s"], 0.0)
        self.assertLess(lc["eta_s"], 120.0)  # sanity bound

    def test_clearance_contains_required_keys(self):
        em = self._em()
        lc = compute_lane_clearance(em, MY_LAT, MY_LNG, MY_HEADING, MY_SPEED)
        for key in ("ambulance_id", "distance_m", "eta_s", "instruction"):
            self.assertIn(key, lc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
