"""Unit tests for alert_throttling.py.

All tests use injected `now_s` timestamps so no real wall-clock I/O is needed.
Tests cover: constants, alert_tier(), submit/heap semantics, priority ordering,
suppression tiers, UI lock/cooldown, tick() integration scenarios.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import alert_throttling as at
from alert_throttling import (
    ALERT_AMBULANCE,
    ALERT_BLIND_SPOT,
    ALERT_COLLISION,
    ALERT_HARD_BRAKING,
    ALERT_LANE_CLEARANCE,
    ALERT_POTHOLE_CONFIRMED,
    ALERT_POTHOLE_PENDING,
    ALERT_PRIORITY,
    ALERT_TTL_S,
    DEFAULT_LOCK_S,
    DEFAULT_TTL_S,
    TIER_ATTENTION,
    TIER_CRITICAL,
    TIER_MINOR,
    TIER_SUPPRESSES,
    UI_LOCK_S,
    AlertThrottler,
    alert_tier,
)

ALL_TYPES = [
    ALERT_COLLISION,
    ALERT_HARD_BRAKING,
    ALERT_AMBULANCE,
    ALERT_LANE_CLEARANCE,
    ALERT_POTHOLE_CONFIRMED,
    ALERT_BLIND_SPOT,
    ALERT_POTHOLE_PENDING,
]

T0 = 1000.0  # arbitrary base timestamp for all tests


def throttler() -> AlertThrottler:
    return AlertThrottler()


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class ConstantsTest(unittest.TestCase):

    def test_all_types_have_priority(self):
        for t in ALL_TYPES:
            self.assertIn(t, ALERT_PRIORITY, f"{t} missing from ALERT_PRIORITY")

    def test_all_types_have_ui_lock(self):
        for t in ALL_TYPES:
            self.assertIn(t, UI_LOCK_S, f"{t} missing from UI_LOCK_S")
            self.assertGreater(UI_LOCK_S[t], 0)

    def test_all_types_have_ttl(self):
        for t in ALL_TYPES:
            self.assertIn(t, ALERT_TTL_S, f"{t} missing from ALERT_TTL_S")
            self.assertGreater(ALERT_TTL_S[t], 0)

    def test_collision_is_highest_priority(self):
        self.assertEqual(ALERT_PRIORITY[ALERT_COLLISION], max(ALERT_PRIORITY.values()))

    def test_pothole_pending_is_lowest_priority(self):
        self.assertEqual(ALERT_PRIORITY[ALERT_POTHOLE_PENDING], min(ALERT_PRIORITY.values()))

    def test_priority_ordering(self):
        ordered = [
            ALERT_COLLISION,
            ALERT_HARD_BRAKING,
            ALERT_AMBULANCE,
            ALERT_LANE_CLEARANCE,
            ALERT_POTHOLE_CONFIRMED,
            ALERT_BLIND_SPOT,
            ALERT_POTHOLE_PENDING,
        ]
        for i in range(len(ordered) - 1):
            self.assertGreater(
                ALERT_PRIORITY[ordered[i]],
                ALERT_PRIORITY[ordered[i + 1]],
                f"{ordered[i]} should outrank {ordered[i+1]}",
            )

    def test_suppression_table_complete(self):
        for tier in (TIER_CRITICAL, TIER_ATTENTION, TIER_MINOR):
            self.assertIn(tier, TIER_SUPPRESSES)

    def test_critical_suppresses_attention_and_minor(self):
        self.assertIn(TIER_ATTENTION, TIER_SUPPRESSES[TIER_CRITICAL])
        self.assertIn(TIER_MINOR, TIER_SUPPRESSES[TIER_CRITICAL])

    def test_attention_suppresses_only_minor(self):
        self.assertIn(TIER_MINOR, TIER_SUPPRESSES[TIER_ATTENTION])
        self.assertNotIn(TIER_CRITICAL, TIER_SUPPRESSES[TIER_ATTENTION])
        self.assertNotIn(TIER_ATTENTION, TIER_SUPPRESSES[TIER_ATTENTION])

    def test_minor_suppresses_nothing(self):
        self.assertEqual(len(TIER_SUPPRESSES[TIER_MINOR]), 0)


# ---------------------------------------------------------------------------
# alert_tier()
# ---------------------------------------------------------------------------

class AlertTierTest(unittest.TestCase):

    def test_collision_is_critical(self):
        self.assertEqual(alert_tier(ALERT_COLLISION), TIER_CRITICAL)

    def test_hard_braking_is_critical(self):
        self.assertEqual(alert_tier(ALERT_HARD_BRAKING), TIER_CRITICAL)

    def test_ambulance_is_critical(self):
        self.assertEqual(alert_tier(ALERT_AMBULANCE), TIER_CRITICAL)

    def test_lane_clearance_is_attention(self):
        self.assertEqual(alert_tier(ALERT_LANE_CLEARANCE), TIER_ATTENTION)

    def test_pothole_confirmed_is_attention(self):
        self.assertEqual(alert_tier(ALERT_POTHOLE_CONFIRMED), TIER_ATTENTION)

    def test_blind_spot_is_attention(self):
        self.assertEqual(alert_tier(ALERT_BLIND_SPOT), TIER_ATTENTION)

    def test_pothole_pending_is_minor(self):
        self.assertEqual(alert_tier(ALERT_POTHOLE_PENDING), TIER_MINOR)

    def test_unknown_type_is_minor(self):
        self.assertEqual(alert_tier("UNKNOWN_TYPE"), TIER_MINOR)


# ---------------------------------------------------------------------------
# Submit / heap semantics
# ---------------------------------------------------------------------------

class SubmitTest(unittest.TestCase):

    def test_submit_returns_true(self):
        th = throttler()
        self.assertTrue(th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0))

    def test_submit_increases_heap_size(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        self.assertEqual(th.heap_size(), 1)

    def test_multiple_submits_increase_heap_size(self):
        th = throttler()
        for typ in ALL_TYPES:
            th.submit(typ, now_s=T0)
        self.assertEqual(th.heap_size(), len(ALL_TYPES))

    def test_duplicate_type_still_accepted(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        self.assertEqual(th.heap_size(), 2)

    def test_submit_with_payload(self):
        th = throttler()
        th.submit(ALERT_COLLISION, payload={"distance_m": 42.5}, now_s=T0)
        result = th.tick(now_s=T0)
        self.assertIsNotNone(result)
        self.assertEqual(result["payload"]["distance_m"], 42.5)

    def test_clear_resets_heap(self):
        th = throttler()
        for typ in ALL_TYPES:
            th.submit(typ, now_s=T0)
        th.clear()
        self.assertEqual(th.heap_size(), 0)

    def test_clear_resets_active(self):
        th = throttler()
        th.submit(ALERT_COLLISION, now_s=T0)
        th.tick(now_s=T0)
        th.clear()
        self.assertIsNone(th.active_alert)


# ---------------------------------------------------------------------------
# Priority ordering via tick()
# ---------------------------------------------------------------------------

class PriorityOrderTest(unittest.TestCase):

    def test_collision_beats_pothole(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.submit(ALERT_COLLISION, now_s=T0)
        result = th.tick(now_s=T0)
        self.assertEqual(result["alert_type"], ALERT_COLLISION)

    def test_hard_braking_beats_blind_spot(self):
        th = throttler()
        th.submit(ALERT_BLIND_SPOT, now_s=T0)
        th.submit(ALERT_HARD_BRAKING, now_s=T0)
        result = th.tick(now_s=T0)
        self.assertEqual(result["alert_type"], ALERT_HARD_BRAKING)

    def test_ambulance_beats_lane_clearance(self):
        th = throttler()
        th.submit(ALERT_LANE_CLEARANCE, now_s=T0)
        th.submit(ALERT_AMBULANCE, now_s=T0)
        result = th.tick(now_s=T0)
        self.assertEqual(result["alert_type"], ALERT_AMBULANCE)

    def test_pothole_confirmed_beats_pending(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_PENDING, now_s=T0)
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        result = th.tick(now_s=T0)
        self.assertEqual(result["alert_type"], ALERT_POTHOLE_CONFIRMED)

    def test_all_types_in_priority_order(self):
        th = throttler()
        # Submit in reverse priority order
        for typ in reversed(ALL_TYPES):
            th.submit(typ, now_s=T0)
        # Each tick surfaces the next-highest priority type (after locking prior)
        expected = list(ALL_TYPES)  # already in descending priority order
        for exp in expected:
            result = th.tick(now_s=T0)
            self.assertEqual(result["alert_type"], exp, f"expected {exp}, got {result['alert_type']}")
            # Expire the UI lock so next tick can surface the next item
            th._ui_lock_until[exp] = T0 - 1.0
            th._active = None

    def test_active_alert_dict_has_correct_fields(self):
        th = throttler()
        th.submit(ALERT_COLLISION, payload={"vehicle_id": "CAR_02"}, now_s=T0)
        result = th.tick(now_s=T0)
        self.assertIn("alert_type", result)
        self.assertIn("priority", result)
        self.assertIn("tier", result)
        self.assertIn("payload", result)
        self.assertEqual(result["alert_type"], ALERT_COLLISION)
        self.assertEqual(result["priority"], ALERT_PRIORITY[ALERT_COLLISION])
        self.assertEqual(result["tier"], TIER_CRITICAL)
        self.assertEqual(result["payload"]["vehicle_id"], "CAR_02")

    def test_active_alert_property_matches_tick_return(self):
        th = throttler()
        th.submit(ALERT_AMBULANCE, now_s=T0)
        result = th.tick(now_s=T0)
        self.assertIs(result, th.active_alert)


# ---------------------------------------------------------------------------
# UI lock (cooldown)
# ---------------------------------------------------------------------------

class UILockTest(unittest.TestCase):

    def test_not_locked_initially(self):
        th = throttler()
        self.assertFalse(th.is_ui_locked(ALERT_POTHOLE_CONFIRMED, now_s=T0))

    def test_locked_after_tick_surfaces_alert(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        self.assertTrue(th.is_ui_locked(ALERT_POTHOLE_CONFIRMED, now_s=T0))

    def test_lock_expires_correctly(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        lock_end = T0 + UI_LOCK_S[ALERT_POTHOLE_CONFIRMED]
        self.assertTrue(th.is_ui_locked(ALERT_POTHOLE_CONFIRMED, now_s=lock_end - 0.001))
        self.assertFalse(th.is_ui_locked(ALERT_POTHOLE_CONFIRMED, now_s=lock_end + 0.001))

    def test_active_clears_when_lock_expires(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        lock_end = T0 + UI_LOCK_S[ALERT_POTHOLE_CONFIRMED]
        result = th.tick(now_s=lock_end + 1.0)
        self.assertIsNone(result)

    def test_locked_entry_discarded_from_heap(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        # Resubmit the same type while locked.
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0 + 1.0)
        # tick() should discard the locked duplicate.
        lock_end = T0 + UI_LOCK_S[ALERT_POTHOLE_CONFIRMED]
        result = th.tick(now_s=T0 + 1.0)
        # Active still holds from the first fire (lock not expired yet).
        self.assertEqual(result["alert_type"], ALERT_POTHOLE_CONFIRMED)
        # Heap should be empty after the locked entry was pruned.
        self.assertEqual(th.heap_size(), 0)

    def test_different_types_have_independent_locks(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        self.assertTrue(th.is_ui_locked(ALERT_POTHOLE_CONFIRMED, now_s=T0))
        self.assertFalse(th.is_ui_locked(ALERT_COLLISION, now_s=T0))

    def test_lock_duration_matches_ui_lock_s(self):
        for alert_type in ALL_TYPES:
            th = throttler()
            th.submit(alert_type, now_s=T0)
            th.tick(now_s=T0)
            expected_lock_end = T0 + UI_LOCK_S[alert_type]
            self.assertTrue(th.is_ui_locked(alert_type, now_s=expected_lock_end - 0.001))
            self.assertFalse(th.is_ui_locked(alert_type, now_s=expected_lock_end + 0.001))

    def test_higher_priority_preempts_active(self):
        th = throttler()
        # Surface a pothole first.
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        self.assertEqual(th.active_alert["alert_type"], ALERT_POTHOLE_CONFIRMED)
        # Collision arrives while pothole is still active.
        th.submit(ALERT_COLLISION, now_s=T0 + 1.0)
        result = th.tick(now_s=T0 + 1.0)
        # Collision preempts pothole.
        self.assertEqual(result["alert_type"], ALERT_COLLISION)

    def test_lower_priority_does_not_preempt_active(self):
        th = throttler()
        th.submit(ALERT_COLLISION, now_s=T0)
        th.tick(now_s=T0)
        # Submit a lower-priority alert.
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0 + 1.0)
        result = th.tick(now_s=T0 + 1.0)
        self.assertEqual(result["alert_type"], ALERT_COLLISION)


# ---------------------------------------------------------------------------
# Suppression
# ---------------------------------------------------------------------------

class SuppressionTest(unittest.TestCase):

    def test_critical_suppresses_attention_during_lock(self):
        th = throttler()
        th.submit(ALERT_HARD_BRAKING, now_s=T0)
        th.tick(now_s=T0)
        # Submit an ATTENTION alert while CRITICAL lock is active.
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0 + 1.0)
        result = th.tick(now_s=T0 + 1.0)
        # Pothole suppressed — active stays as hard_braking.
        self.assertEqual(result["alert_type"], ALERT_HARD_BRAKING)

    def test_critical_suppresses_minor_during_lock(self):
        th = throttler()
        th.submit(ALERT_AMBULANCE, now_s=T0)
        th.tick(now_s=T0)
        th.submit(ALERT_POTHOLE_PENDING, now_s=T0 + 1.0)
        result = th.tick(now_s=T0 + 1.0)
        self.assertEqual(result["alert_type"], ALERT_AMBULANCE)

    def test_suppressed_alert_surfaces_after_critical_lock_expires(self):
        th = throttler()
        th.submit(ALERT_HARD_BRAKING, now_s=T0)
        th.tick(now_s=T0)
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0 + 1.0)
        # Fast-forward past hard_braking lock end.
        lock_end = T0 + UI_LOCK_S[ALERT_HARD_BRAKING]
        result = th.tick(now_s=lock_end + 0.5)
        # Pothole should now surface (if its own TTL hasn't expired).
        self.assertIsNotNone(result)
        self.assertEqual(result["alert_type"], ALERT_POTHOLE_CONFIRMED)

    def test_attention_suppresses_minor_during_lock(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        th.submit(ALERT_POTHOLE_PENDING, now_s=T0 + 0.5)
        result = th.tick(now_s=T0 + 0.5)
        # Pothole pending is MINOR — suppressed by ATTENTION active.
        self.assertEqual(result["alert_type"], ALERT_POTHOLE_CONFIRMED)

    def test_attention_does_not_suppress_critical(self):
        th = throttler()
        # Surface an ATTENTION alert first.
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        th.tick(now_s=T0)
        # CRITICAL arrives while ATTENTION lock is active.
        th.submit(ALERT_COLLISION, now_s=T0 + 0.5)
        result = th.tick(now_s=T0 + 0.5)
        # COLLISION (CRITICAL) must preempt.
        self.assertEqual(result["alert_type"], ALERT_COLLISION)

    def test_critical_does_not_suppress_critical(self):
        th = throttler()
        # HARD_BRAKING is active (CRITICAL).
        th.submit(ALERT_HARD_BRAKING, now_s=T0)
        th.tick(now_s=T0)
        # COLLISION (also CRITICAL, higher priority) arrives.
        th.submit(ALERT_COLLISION, now_s=T0 + 0.5)
        result = th.tick(now_s=T0 + 0.5)
        # COLLISION preempts HARD_BRAKING even though both are CRITICAL.
        self.assertEqual(result["alert_type"], ALERT_COLLISION)

    def test_suppressed_alert_stays_in_heap(self):
        th = throttler()
        th.submit(ALERT_AMBULANCE, now_s=T0)
        th.tick(now_s=T0)
        th.submit(ALERT_BLIND_SPOT, now_s=T0 + 1.0)
        # tick() with suppression active; heap should still hold BLIND_SPOT.
        th.tick(now_s=T0 + 1.0)
        self.assertEqual(th.heap_size(), 1)

    def test_no_suppression_when_idle(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_PENDING, now_s=T0)
        result = th.tick(now_s=T0)
        # No active alert, no suppression — MINOR should surface.
        self.assertIsNotNone(result)
        self.assertEqual(result["alert_type"], ALERT_POTHOLE_PENDING)


# ---------------------------------------------------------------------------
# TTL / expiry
# ---------------------------------------------------------------------------

class TTLTest(unittest.TestCase):

    def test_expired_entry_not_surfaced(self):
        th = throttler()
        th.submit(ALERT_COLLISION, now_s=T0)
        # Advance past COLLISION TTL.
        expired_at = T0 + ALERT_TTL_S[ALERT_COLLISION] + 1.0
        result = th.tick(now_s=expired_at)
        self.assertIsNone(result)

    def test_expired_entry_removed_from_heap(self):
        th = throttler()
        th.submit(ALERT_COLLISION, now_s=T0)
        expired_at = T0 + ALERT_TTL_S[ALERT_COLLISION] + 1.0
        th.tick(now_s=expired_at)
        self.assertEqual(th.heap_size(), 0)

    def test_non_expired_entry_still_surfaces(self):
        th = throttler()
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        # Advance just before TTL.
        almost_expired = T0 + ALERT_TTL_S[ALERT_POTHOLE_CONFIRMED] - 0.1
        result = th.tick(now_s=almost_expired)
        self.assertIsNotNone(result)
        self.assertEqual(result["alert_type"], ALERT_POTHOLE_CONFIRMED)

    def test_mixed_expiry_surfaces_valid_entry(self):
        th = throttler()
        th.submit(ALERT_COLLISION, now_s=T0)
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=T0)
        # Advance past COLLISION TTL (5s) but within POTHOLE TTL (30s).
        t = T0 + ALERT_TTL_S[ALERT_COLLISION] + 1.0
        result = th.tick(now_s=t)
        self.assertIsNotNone(result)
        self.assertEqual(result["alert_type"], ALERT_POTHOLE_CONFIRMED)


# ---------------------------------------------------------------------------
# Empty / no-alert cases
# ---------------------------------------------------------------------------

class EmptyTest(unittest.TestCase):

    def test_tick_on_empty_heap_returns_none(self):
        th = throttler()
        self.assertIsNone(th.tick(now_s=T0))

    def test_active_alert_initially_none(self):
        th = throttler()
        self.assertIsNone(th.active_alert)

    def test_heap_size_initially_zero(self):
        th = throttler()
        self.assertEqual(th.heap_size(), 0)

    def test_clear_on_empty_throttler_is_safe(self):
        th = throttler()
        th.clear()  # must not raise
        self.assertIsNone(th.active_alert)
        self.assertEqual(th.heap_size(), 0)


# ---------------------------------------------------------------------------
# Scenario / integration
# ---------------------------------------------------------------------------

class ScenarioTest(unittest.TestCase):

    def test_pothole_then_hard_braking_suppresses_pothole(self):
        """Pothole fires first; hard braking arrives and takes over,
        suppressing any subsequent pothole re-enqueue."""
        th = throttler()
        t = T0

        # Pothole confirmed surfaces.
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=t)
        r = th.tick(now_s=t)
        self.assertEqual(r["alert_type"], ALERT_POTHOLE_CONFIRMED)

        # Hard braking arrives 1 second later.
        t += 1.0
        th.submit(ALERT_HARD_BRAKING, now_s=t)
        r = th.tick(now_s=t)
        self.assertEqual(r["alert_type"], ALERT_HARD_BRAKING)

        # Pothole is re-submitted (e.g. from next status loop tick).
        t += 0.5
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=t)
        r = th.tick(now_s=t)
        # Hard braking still active (CRITICAL) — pothole suppressed.
        self.assertEqual(r["alert_type"], ALERT_HARD_BRAKING)

    def test_emergency_clears_then_pothole_surfaces(self):
        """After a CRITICAL alert lock expires, suppressed ATTENTION alert surfaces."""
        th = throttler()
        t = T0

        th.submit(ALERT_AMBULANCE, now_s=t)
        th.tick(now_s=t)

        # Submit pothole while ambulance is active (suppressed).
        t += 2.0
        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=t)
        r = th.tick(now_s=t)
        self.assertEqual(r["alert_type"], ALERT_AMBULANCE)  # still CRITICAL

        # Advance past ambulance lock.
        t = T0 + UI_LOCK_S[ALERT_AMBULANCE] + 1.0
        r = th.tick(now_s=t)
        # Pothole TTL (30s) is still valid; it must surface now.
        self.assertIsNotNone(r)
        self.assertEqual(r["alert_type"], ALERT_POTHOLE_CONFIRMED)

    def test_collision_preempts_all_lower_alerts(self):
        """All lower-priority alerts are submitted; collision arrives and wins."""
        th = throttler()
        t = T0

        for typ in [ALERT_BLIND_SPOT, ALERT_POTHOLE_CONFIRMED,
                    ALERT_LANE_CLEARANCE, ALERT_HARD_BRAKING]:
            th.submit(typ, now_s=t)

        th.submit(ALERT_COLLISION, now_s=t)
        r = th.tick(now_s=t)
        self.assertEqual(r["alert_type"], ALERT_COLLISION)

    def test_queue_drains_in_priority_order_after_each_lock(self):
        """Submit all types; each lock is manually expired so they drain
        one-by-one in descending priority order."""
        th = throttler()
        t = T0

        for typ in ALL_TYPES:
            th.submit(typ, now_s=t)

        order = list(ALL_TYPES)  # already sorted highest to lowest
        for exp in order:
            r = th.tick(now_s=t)
            self.assertEqual(r["alert_type"], exp)
            # Expire lock and clear active so next type can surface.
            th._ui_lock_until[exp] = t - 1.0
            th._active = None

    def test_repeated_submits_during_lock_do_not_duplicate(self):
        """Re-submitting while locked should produce no extra activations."""
        th = throttler()
        t = T0

        th.submit(ALERT_POTHOLE_CONFIRMED, now_s=t)
        th.tick(now_s=t)
        self.assertEqual(th.active_alert["alert_type"], ALERT_POTHOLE_CONFIRMED)

        # Simulate status loop re-submitting every 100ms while locked.
        for i in range(5):
            t += 0.1
            th.submit(ALERT_POTHOLE_CONFIRMED, now_s=t)
            r = th.tick(now_s=t)
            self.assertEqual(r["alert_type"], ALERT_POTHOLE_CONFIRMED)

        # Heap should be empty (all locked duplicates discarded).
        self.assertEqual(th.heap_size(), 0)

    def test_payload_forwarded_from_submit_to_active(self):
        th = throttler()
        meta = {"vehicle_id": "TRUCK_07", "distance_m": 38.2, "ttc_s": 1.9}
        th.submit(ALERT_COLLISION, payload=meta, now_s=T0)
        r = th.tick(now_s=T0)
        self.assertEqual(r["payload"], meta)


if __name__ == "__main__":
    unittest.main(verbosity=2)
