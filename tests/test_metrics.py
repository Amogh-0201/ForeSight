"""M8 acceptance test — the headless metrics run (run_tests.py).

Asserts the Results-slide numbers hold: 100% precision/recall, zero false
alarms broadcast, both potholes confirmed by consensus, a measurable confirm
latency, and at least one pre-arrival warning.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import run_tests


class MetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nodes, bus = run_tests.run_scenario(time_factor=25.0)
        cls.m = run_tests.compute_metrics(nodes, bus)

    def test_precision_and_recall_100(self):
        self.assertEqual(self.m["precision"], 100.0)
        self.assertEqual(self.m["recall"], 100.0)

    def test_no_false_alarms_broadcast(self):
        self.assertEqual(self.m["fp"], 0)

    def test_both_potholes_confirmed(self):
        self.assertEqual(self.m["confirmed"], 2)
        self.assertEqual(self.m["total_potholes"], 2)

    def test_confirm_latency_is_positive(self):
        self.assertGreater(self.m["median_latency"], 0)

    def test_at_least_one_pre_arrival_warning(self):
        self.assertGreaterEqual(self.m["pre_arrival"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
