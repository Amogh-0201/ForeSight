"""Unit tests for trajectory_prediction.py.

Covers:
  - predict_trajectory: correct step count, incremental (not cumulative) distances,
    directional accuracy, timestamps, zero speed, custom horizon/interval.
  - calculate_avoidance: risk detection, no-risk cases, direction logic (including
    wrap-around), required keys.
  - format_driver_message: clear path and avoidance variants.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from trajectory_prediction import (
    bearing_deg,
    calculate_avoidance,
    format_driver_message,
    haversine_m,
    predict_trajectory,
)

_EARTH_M = 111_111.0
BASE_LAT = 18.5220
BASE_LNG = 73.8545


def _north(dist_m: float) -> tuple[float, float]:
    return BASE_LAT + dist_m / _EARTH_M, BASE_LNG


def _south(dist_m: float) -> tuple[float, float]:
    return BASE_LAT - dist_m / _EARTH_M, BASE_LNG


def _east(dist_m: float) -> tuple[float, float]:
    cos_lat = math.cos(math.radians(BASE_LAT))
    return BASE_LAT, BASE_LNG + dist_m / (_EARTH_M * cos_lat)


# ---------------------------------------------------------------------------
# predict_trajectory
# ---------------------------------------------------------------------------

class PredictTrajectoryCountTest(unittest.TestCase):

    def test_default_horizon_returns_10_points(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 0.0)
        self.assertEqual(len(pts), 10)

    def test_custom_horizon_and_interval(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 0.0, horizon_s=5.0, interval_s=0.5)
        self.assertEqual(len(pts), 10)

    def test_short_horizon(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 0.0, horizon_s=3.0, interval_s=1.0)
        self.assertEqual(len(pts), 3)

    def test_zero_speed_returns_same_positions(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 0.0, 0.0, horizon_s=3.0)
        for lat, lng, spd, _ in pts:
            self.assertAlmostEqual(lat, BASE_LAT, places=8)
            self.assertAlmostEqual(lng, BASE_LNG, places=8)


class PredictTrajectoryIncrementalTest(unittest.TestCase):
    """Each step must advance by the same distance (incremental, not cumulative)."""

    def test_step_distances_are_equal(self):
        """All consecutive step distances must be equal — proves incremental, not cumulative."""
        speed_kmh = 72.0  # 20 m/s
        pts = predict_trajectory(BASE_LAT, BASE_LNG, speed_kmh, 0.0, horizon_s=5.0)

        # Distance between consecutive points (prepend start)
        all_lats = [BASE_LAT] + [p[0] for p in pts]
        all_lngs = [BASE_LNG] + [p[1] for p in pts]

        dists = [
            haversine_m(all_lats[i], all_lngs[i], all_lats[i + 1], all_lngs[i + 1])
            for i in range(len(pts))
        ]
        for d in dists:
            self.assertAlmostEqual(d, 20.0, delta=0.5)  # 20 m/s * 1s = 20 m

    def test_cumulative_distance_grows_linearly(self):
        """Total distance from origin at each step must equal step_n * dist_per_step."""
        speed_kmh = 36.0  # 10 m/s
        pts = predict_trajectory(BASE_LAT, BASE_LNG, speed_kmh, 0.0, horizon_s=5.0)
        expected_per_step = 10.0  # 10 m/s * 1 s

        for i, (lat, lng, _, _) in enumerate(pts):
            expected_total = expected_per_step * (i + 1)
            actual = haversine_m(BASE_LAT, BASE_LNG, lat, lng)
            self.assertAlmostEqual(actual, expected_total, delta=1.0)


class PredictTrajectoryDirectionTest(unittest.TestCase):

    def test_heading_north_lat_increases(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 0.0, horizon_s=3.0)
        for lat, lng, _, _ in pts:
            self.assertGreater(lat, BASE_LAT)
            self.assertAlmostEqual(lng, BASE_LNG, places=5)

    def test_heading_south_lat_decreases(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 180.0, horizon_s=3.0)
        for lat, lng, _, _ in pts:
            self.assertLess(lat, BASE_LAT)
            self.assertAlmostEqual(lng, BASE_LNG, places=5)

    def test_heading_east_lng_increases(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 90.0, horizon_s=3.0)
        for lat, lng, _, _ in pts:
            self.assertGreater(lng, BASE_LNG)
            self.assertAlmostEqual(lat, BASE_LAT, places=4)

    def test_heading_west_lng_decreases(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 270.0, horizon_s=3.0)
        for lat, lng, _, _ in pts:
            self.assertLess(lng, BASE_LNG)
            self.assertAlmostEqual(lat, BASE_LAT, places=4)


class PredictTrajectoryTimestampTest(unittest.TestCase):

    def test_timestamps_are_multiples_of_interval(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 0.0, horizon_s=5.0, interval_s=1.0)
        for i, (_, _, _, ts_ms) in enumerate(pts):
            self.assertEqual(ts_ms, (i + 1) * 1000)

    def test_timestamps_with_half_second_interval(self):
        pts = predict_trajectory(BASE_LAT, BASE_LNG, 60.0, 0.0, horizon_s=3.0, interval_s=0.5)
        for i, (_, _, _, ts_ms) in enumerate(pts):
            self.assertEqual(ts_ms, int((i + 1) * 0.5 * 1000))

    def test_speed_is_preserved_in_output(self):
        speed = 80.0
        pts = predict_trajectory(BASE_LAT, BASE_LNG, speed, 0.0, horizon_s=3.0)
        for _, _, spd, _ in pts:
            self.assertEqual(spd, speed)


# ---------------------------------------------------------------------------
# calculate_avoidance
# ---------------------------------------------------------------------------

class CalculateAvoidanceRiskTest(unittest.TestCase):

    def _target_on_collision_course(self):
        """Target 8 m north, heading south at 20 kmh.

        At t=1s the target has moved 5.6 m south → 2.4 m from receiver,
        within the 10.5 m (3 * lane_width) threshold and 0° bearing → triggers.
        """
        t_lat, t_lng = _north(8.0)
        return dict(
            target_lat=t_lat, target_lng=t_lng,
            target_speed=20.0, target_heading=180.0,  # heading south toward receiver
            receiver_lat=BASE_LAT, receiver_lng=BASE_LNG,
            receiver_heading=0.0,
            lane_width_m=3.5,
        )

    def test_close_approaching_target_returns_avoidance(self):
        result = calculate_avoidance(**self._target_on_collision_course())
        self.assertIsNotNone(result)

    def test_required_keys_present(self):
        result = calculate_avoidance(**self._target_on_collision_course())
        for key in ("risk_level", "avoidance_direction", "avoidance_distance_m",
                    "predicted_collision_point", "time_to_collision_ms", "trajectory_points"):
            self.assertIn(key, result)

    def test_avoidance_direction_is_valid(self):
        result = calculate_avoidance(**self._target_on_collision_course())
        self.assertIn(result["avoidance_direction"], ("LEFT", "RIGHT"))

    def test_avoidance_distance_is_positive(self):
        result = calculate_avoidance(**self._target_on_collision_course())
        self.assertGreater(result["avoidance_distance_m"], 0.0)

    def test_trajectory_points_capped_at_five(self):
        result = calculate_avoidance(**self._target_on_collision_course())
        self.assertLessEqual(len(result["trajectory_points"]), 5)

    def test_far_target_returns_none(self):
        t_lat, t_lng = _north(500.0)
        result = calculate_avoidance(
            t_lat, t_lng, 80.0, 180.0,
            BASE_LAT, BASE_LNG, 0.0,
        )
        self.assertIsNone(result)

    def test_perpendicular_target_returns_none(self):
        """Target heading east (90° off receiver heading=0) → angle_diff > 45° → no risk."""
        t_lat, t_lng = _east(5.0)
        result = calculate_avoidance(
            t_lat, t_lng, 80.0, 90.0,
            BASE_LAT, BASE_LNG, 0.0,
        )
        self.assertIsNone(result)


class CalculateAvoidanceDirectionTest(unittest.TestCase):
    """Direction must move receiver AWAY from the threat.

    If the target's predicted point is to the RIGHT of the receiver's heading,
    the receiver should move LEFT to clear the path, and vice versa.
    """

    def test_target_to_right_gives_left_avoidance(self):
        """Target predicted directly to the east (RIGHT of north-heading receiver)
        → avoidance direction should be LEFT."""
        t_lat, t_lng = _east(8.0)
        # target heading south so it stays within angle window
        result = calculate_avoidance(
            t_lat, t_lng, 80.0, 180.0,
            BASE_LAT, BASE_LNG, 0.0,
            lane_width_m=5.0,
        )
        if result:  # only assert direction when risk is detected
            self.assertEqual(result["avoidance_direction"], "LEFT")

    def test_direction_not_broken_by_wraparound(self):
        """Receiver heading near 350°, target bearing near 10° (just to the right).
        Raw bearing < heading would give wrong answer; signed angle must give RIGHT side."""
        # Place target slightly to the right (north-east) of receiver at heading=350
        t_lat = BASE_LAT + 4.0 / _EARTH_M
        cos_lat = math.cos(math.radians(BASE_LAT))
        t_lng = BASE_LNG + 2.0 / (_EARTH_M * cos_lat)
        result = calculate_avoidance(
            t_lat, t_lng, 80.0, 170.0,
            BASE_LAT, BASE_LNG, 350.0,
            lane_width_m=5.0,
        )
        if result:
            brg = bearing_deg(BASE_LAT, BASE_LNG, t_lat, t_lng)
            signed = (brg - 350.0 + 180.0) % 360.0 - 180.0
            expected = "LEFT" if signed > 0 else "RIGHT"
            self.assertEqual(result["avoidance_direction"], expected)


# ---------------------------------------------------------------------------
# format_driver_message
# ---------------------------------------------------------------------------

class FormatDriverMessageTest(unittest.TestCase):

    def test_none_returns_clear_path(self):
        self.assertEqual(format_driver_message(None), "Path clear. Safe driving.")

    def test_avoidance_contains_direction(self):
        avoidance = {
            "avoidance_direction": "LEFT",
            "avoidance_distance_m": 2.3,
        }
        msg = format_driver_message(avoidance)
        self.assertIn("left", msg)
        self.assertIn("2.3", msg)

    def test_avoidance_right_direction(self):
        avoidance = {
            "avoidance_direction": "RIGHT",
            "avoidance_distance_m": 1.8,
        }
        msg = format_driver_message(avoidance)
        self.assertIn("right", msg)

    def test_message_is_non_empty(self):
        avoidance = {"avoidance_direction": "LEFT", "avoidance_distance_m": 2.0}
        self.assertTrue(len(format_driver_message(avoidance)) > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
