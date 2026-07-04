"""M2 acceptance test — sensor fusion against the scripted event log.

Spec M2 acceptance (Section 11 + the fixture in the spec):

    t=1000ms CAMERA POTHOLE  -> queue
    t=1120ms IMU z=3.1       -> match within 250ms  => VALIDATED (Pothole A)
    t=3000ms CAMERA SHADOW   -> queue
    (no jolt)                -> expires at 3250ms    => REJECTED (shadow)
    t=5000ms IMU z=2.8       -> jolt, queue empty    => DISCARDED (bump)
    t=7000ms CAMERA POTHOLE  -> queue
    t=7120ms IMU z=3.4       -> match                => VALIDATED (Pothole B)

    Expected: validated=2, rejected/discarded=2
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fusion import FusionEngine

# Distinct coordinates for the four features (values irrelevant to fusion logic).
A = (18.5205, 73.8525)
S = (18.5218, 73.8538)
B = (18.5246, 73.8566)


class FusionScriptedLogTest(unittest.TestCase):
    def test_scripted_event_log(self):
        fe = FusionEngine()
        validated = []

        # --- Pothole A: camera then jolt 120 ms later (within the 250 ms window)
        fe.on_camera(1000, A[0], A[1], "POTHOLE")
        hz = fe.on_imu(1120, 3.1)
        self.assertIsNotNone(hz, "Pothole A should validate")
        validated.append(hz)

        # --- Shadow: camera hit with no jolt -> ages out just past the window
        fe.on_camera(3000, S[0], S[1], "SHADOW")
        fe.expire_stale(3300)  # 300 ms > 250 ms window -> lone shadow rejected

        # --- Speed bump: a jolt with nothing queued -> lone bump discarded
        self.assertIsNone(fe.on_imu(5000, 2.8), "lone bump should be discarded")

        # --- Pothole B: camera then jolt 120 ms later
        fe.on_camera(7000, B[0], B[1], "POTHOLE")
        hz = fe.on_imu(7120, 3.4)
        self.assertIsNotNone(hz, "Pothole B should validate")
        validated.append(hz)

        # Flush any residue (none expected).
        fe.expire_stale(10_000)

        # --- Acceptance assertions -----------------------------------------
        self.assertEqual(fe.validated_count, 2)
        self.assertEqual(fe.rejected_count, 2)
        self.assertEqual(fe.rejected_camera_count, 1)   # the shadow
        self.assertEqual(fe.discarded_jolt_count, 1)    # the bump

        # Validated hazards are the two real potholes, at their own coordinates.
        self.assertEqual({h.hazard_type for h in validated}, {"POTHOLE"})
        self.assertAlmostEqual(validated[0].lat, A[0], places=4)
        self.assertAlmostEqual(validated[1].lat, B[0], places=4)

        # severity = clamp(round(z_g), 1, 5): round(3.1)=3, round(3.4)=3
        self.assertEqual(validated[0].severity, 3)
        self.assertEqual(validated[1].severity, 3)

        print(f"validated={fe.validated_count}, rejected={fe.rejected_count}")


class FusionEdgeCaseTest(unittest.TestCase):
    def test_subthreshold_imu_is_not_a_jolt(self):
        fe = FusionEngine()
        fe.on_camera(1000, A[0], A[1], "SHADOW")
        # Shadow's own sub-threshold IMU (z=1.0) must not validate anything.
        self.assertIsNone(fe.on_imu(1100, 1.0))
        self.assertEqual(fe.validated_count, 0)

    def test_jolt_just_outside_window_does_not_match(self):
        fe = FusionEngine()
        fe.on_camera(1000, A[0], A[1], "POTHOLE")
        # 251 ms later -> outside the 250 ms window: camera expired, jolt lone.
        self.assertIsNone(fe.on_imu(1251, 3.1))
        self.assertEqual(fe.validated_count, 0)
        self.assertEqual(fe.rejected_camera_count, 1)
        self.assertEqual(fe.discarded_jolt_count, 1)

    def test_jolt_at_window_edge_matches(self):
        fe = FusionEngine()
        fe.on_camera(1000, A[0], A[1], "POTHOLE")
        # Exactly 250 ms later -> still within the window (inclusive).
        self.assertIsNotNone(fe.on_imu(1250, 3.1))
        self.assertEqual(fe.validated_count, 1)

    def test_severity_clamps_high_g(self):
        fe = FusionEngine()
        fe.on_camera(1000, A[0], A[1], "POTHOLE")
        hz = fe.on_imu(1100, 9.9)  # round -> 10, clamps to 5
        self.assertEqual(hz.severity, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
