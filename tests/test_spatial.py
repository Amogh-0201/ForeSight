"""M1 tests — grid hashing, haversine, and the local hazard map lookahead."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from protocol import STATE_CONFIRMED, STATE_PENDING
from spatial import LocalHazardMap, bearing_deg, grid_id, haversine_m


def hazard(lat, lng, state):
    return {
        "grid_id": grid_id(lat, lng),
        "lat": lat,
        "lng": lng,
        "hazard_type": "POTHOLE",
        "severity": 3,
        "reporters": {"R1"},
        "first_seen_ms": 0,
        "last_seen_ms": 0,
        "state": state,
    }


class GridHashTest(unittest.TestCase):
    def test_format(self):
        self.assertEqual(grid_id(18.5205, 73.8525), "18.5205_73.8525")

    def test_nearby_fixes_share_a_cell(self):
        # Two GPS fixes ~a few metres apart must hash to the same cell so
        # independent reports of one pothole collapse onto one key.
        a = grid_id(18.52051, 73.85249)
        b = grid_id(18.52048, 73.85252)
        self.assertEqual(a, b)

    def test_far_fixes_differ(self):
        self.assertNotEqual(grid_id(18.5205, 73.8525), grid_id(18.5246, 73.8566))


class GeometryTest(unittest.TestCase):
    def test_zero_distance(self):
        self.assertAlmostEqual(haversine_m(18.52, 73.85, 18.52, 73.85), 0.0, places=6)

    def test_one_degree_latitude_is_about_111km(self):
        d = haversine_m(0.0, 0.0, 1.0, 0.0)
        self.assertAlmostEqual(d, 111_195, delta=200)

    def test_bearing_north(self):
        self.assertAlmostEqual(bearing_deg(18.52, 73.85, 18.53, 73.85), 0.0, delta=0.5)

    def test_bearing_east(self):
        self.assertAlmostEqual(bearing_deg(18.52, 73.85, 18.52, 73.86), 90.0, delta=0.5)


class LocalHazardMapTest(unittest.TestCase):
    def setUp(self):
        self.m = LocalHazardMap()

    def test_put_get_contains_len_remove(self):
        hz = hazard(18.5205, 73.8525, STATE_PENDING)
        self.m.put(hz)
        self.assertEqual(len(self.m), 1)
        self.assertIn(hz["grid_id"], self.m)
        self.assertIs(self.m.get(hz["grid_id"]), hz)
        self.assertIs(self.m.at(18.52051, 73.85252), hz)  # same cell
        self.m.remove(hz["grid_id"])
        self.assertEqual(len(self.m), 0)


class LookaheadTest(unittest.TestCase):
    def setUp(self):
        self.m = LocalHazardMap()
        self.lat, self.lng, self.heading = 18.5200, 73.8525, 0.0  # heading north

    def test_confirmed_ahead_is_found(self):
        self.m.put(hazard(18.5205, 73.8525, STATE_CONFIRMED))  # ~55 m north
        hit = self.m.nearest_confirmed_ahead(self.lat, self.lng, self.heading, 150)
        self.assertIsNotNone(hit)
        self.assertLess(hit["distance_m"], 150)

    def test_pending_ahead_is_ignored(self):
        self.m.put(hazard(18.5205, 73.8525, STATE_PENDING))
        hit = self.m.nearest_confirmed_ahead(self.lat, self.lng, self.heading, 150)
        self.assertIsNone(hit)

    def test_behind_is_ignored(self):
        self.m.put(hazard(18.5195, 73.8525, STATE_CONFIRMED))  # south = behind
        hit = self.m.nearest_confirmed_ahead(self.lat, self.lng, self.heading, 150)
        self.assertIsNone(hit)

    def test_beyond_lookahead_is_ignored(self):
        self.m.put(hazard(18.5220, 73.8525, STATE_CONFIRMED))  # ~222 m north
        hit = self.m.nearest_confirmed_ahead(self.lat, self.lng, self.heading, 150)
        self.assertIsNone(hit)

    def test_nearest_of_several_is_returned(self):
        self.m.put(hazard(18.5205, 73.8525, STATE_CONFIRMED))  # ~55 m
        self.m.put(hazard(18.5210, 73.8525, STATE_CONFIRMED))  # ~111 m
        hit = self.m.nearest_confirmed_ahead(self.lat, self.lng, self.heading, 150)
        self.assertAlmostEqual(hit["lat"], 18.5205, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
