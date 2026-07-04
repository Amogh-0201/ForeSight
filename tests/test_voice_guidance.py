"""Unit tests for voice_guidance.py.

All tests use a mock speaker so no network call or audio hardware is needed.
Tests cover: constants, queue ordering, deduplication, cooldown, custom messages,
peek/pop semantics, speak_next(), and the async run() loop.
"""

import asyncio
import os
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import voice_guidance as vg
from voice_guidance import (
    ALERT_AMBULANCE,
    ALERT_BLIND_SPOT,
    ALERT_CLEAR,
    ALERT_COLLISION,
    ALERT_COOLDOWN_S,
    ALERT_HARD_BRAKING,
    ALERT_POTHOLE,
    ALERT_PRIORITY,
    DEFAULT_MESSAGES,
    VoiceGuidance,
)


# ---------------------------------------------------------------------------
# Shared mock speaker
# ---------------------------------------------------------------------------

class CapturingSpeaker:
    """Async speaker that records every (text, voice) call."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, text: str, voice: str) -> None:
        self.calls.append((text, voice))


def _guidance(speaker=None) -> tuple[VoiceGuidance, CapturingSpeaker]:
    sp = speaker or CapturingSpeaker()
    return VoiceGuidance(speaker=sp), sp


def run(coro):
    """Run a coroutine synchronously."""
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class ConstantsTest(unittest.TestCase):

    def test_all_alert_types_have_priority(self):
        for typ in (ALERT_COLLISION, ALERT_AMBULANCE, ALERT_HARD_BRAKING,
                    ALERT_POTHOLE, ALERT_BLIND_SPOT, ALERT_CLEAR):
            self.assertIn(typ, ALERT_PRIORITY)

    def test_all_alert_types_have_cooldown(self):
        for typ in (ALERT_COLLISION, ALERT_AMBULANCE, ALERT_HARD_BRAKING,
                    ALERT_POTHOLE, ALERT_BLIND_SPOT, ALERT_CLEAR):
            self.assertIn(typ, ALERT_COOLDOWN_S)
            self.assertGreater(ALERT_COOLDOWN_S[typ], 0)

    def test_all_alert_types_have_default_message(self):
        for typ in (ALERT_COLLISION, ALERT_AMBULANCE, ALERT_HARD_BRAKING,
                    ALERT_POTHOLE, ALERT_BLIND_SPOT, ALERT_CLEAR):
            self.assertIn(typ, DEFAULT_MESSAGES)
            self.assertGreater(len(DEFAULT_MESSAGES[typ]), 0)

    def test_collision_is_highest_priority(self):
        self.assertEqual(ALERT_PRIORITY[ALERT_COLLISION], min(ALERT_PRIORITY.values()))

    def test_clear_path_is_lowest_priority(self):
        self.assertEqual(ALERT_PRIORITY[ALERT_CLEAR], max(ALERT_PRIORITY.values()))

    def test_priority_strictly_ordered(self):
        # COLLISION < AMBULANCE < HARD_BRAKING < POTHOLE < BLIND_SPOT < CLEAR
        order = [ALERT_COLLISION, ALERT_AMBULANCE, ALERT_HARD_BRAKING,
                 ALERT_POTHOLE, ALERT_BLIND_SPOT, ALERT_CLEAR]
        for i in range(len(order) - 1):
            self.assertLess(ALERT_PRIORITY[order[i]], ALERT_PRIORITY[order[i + 1]])


# ---------------------------------------------------------------------------
# Queue semantics
# ---------------------------------------------------------------------------

class QueueTest(unittest.TestCase):

    def test_empty_queue_peek_returns_none(self):
        g, _ = _guidance()
        self.assertIsNone(g.peek())

    def test_empty_queue_pop_returns_none(self):
        g, _ = _guidance()
        self.assertIsNone(g.pop())

    def test_empty_queue_size_is_zero(self):
        g, _ = _guidance()
        self.assertEqual(g.queue_size(), 0)

    def test_enqueue_increases_size(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        self.assertEqual(g.queue_size(), 1)

    def test_peek_does_not_remove(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        g.peek()
        g.peek()
        self.assertEqual(g.queue_size(), 1)

    def test_pop_removes_item(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        result = g.pop()
        self.assertIsNotNone(result)
        self.assertEqual(g.queue_size(), 0)

    def test_pop_returns_correct_type_and_message(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        alert_type, message = g.pop()
        self.assertEqual(alert_type, ALERT_POTHOLE)
        self.assertEqual(message, DEFAULT_MESSAGES[ALERT_POTHOLE])


# ---------------------------------------------------------------------------
# Priority ordering
# ---------------------------------------------------------------------------

class PriorityOrderTest(unittest.TestCase):

    def test_collision_beats_pothole(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        g.enqueue(ALERT_COLLISION)
        alert_type, _ = g.pop()
        self.assertEqual(alert_type, ALERT_COLLISION)

    def test_ambulance_beats_hard_braking(self):
        g, _ = _guidance()
        g.enqueue(ALERT_HARD_BRAKING)
        g.enqueue(ALERT_AMBULANCE)
        alert_type, _ = g.pop()
        self.assertEqual(alert_type, ALERT_AMBULANCE)

    def test_three_alerts_correct_order(self):
        g, _ = _guidance()
        g.enqueue(ALERT_CLEAR)
        g.enqueue(ALERT_BLIND_SPOT)
        g.enqueue(ALERT_COLLISION)
        types = [g.pop()[0], g.pop()[0], g.pop()[0]]
        self.assertEqual(types, [ALERT_COLLISION, ALERT_BLIND_SPOT, ALERT_CLEAR])

    def test_all_six_alert_types_ordered_correctly(self):
        g, _ = _guidance()
        for t in (ALERT_CLEAR, ALERT_BLIND_SPOT, ALERT_POTHOLE,
                  ALERT_HARD_BRAKING, ALERT_AMBULANCE, ALERT_COLLISION):
            g.enqueue(t)
        expected = [ALERT_COLLISION, ALERT_AMBULANCE, ALERT_HARD_BRAKING,
                    ALERT_POTHOLE, ALERT_BLIND_SPOT, ALERT_CLEAR]
        popped = [g.pop()[0] for _ in range(6)]
        self.assertEqual(popped, expected)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

class DeduplicationTest(unittest.TestCase):

    def test_same_type_not_queued_twice(self):
        g, _ = _guidance()
        r1 = g.enqueue(ALERT_POTHOLE)
        r2 = g.enqueue(ALERT_POTHOLE)
        self.assertTrue(r1)
        self.assertFalse(r2)
        self.assertEqual(g.queue_size(), 1)

    def test_different_types_both_queued(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        g.enqueue(ALERT_COLLISION)
        self.assertEqual(g.queue_size(), 2)

    def test_after_pop_same_type_can_enqueue_again(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        g.pop()
        r = g.enqueue(ALERT_POTHOLE)
        self.assertTrue(r)
        self.assertEqual(g.queue_size(), 1)


# ---------------------------------------------------------------------------
# Cooldown
# ---------------------------------------------------------------------------

class CooldownTest(unittest.TestCase):

    def test_not_on_cooldown_initially(self):
        g, _ = _guidance()
        self.assertFalse(g.is_on_cooldown(ALERT_POTHOLE))

    def test_on_cooldown_after_speak_next(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        run(g.speak_next())
        self.assertTrue(g.is_on_cooldown(ALERT_POTHOLE))

    def test_cooldown_blocks_enqueue(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        run(g.speak_next())
        result = g.enqueue(ALERT_POTHOLE)
        self.assertFalse(result)

    def test_expired_cooldown_allows_reenqueue(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        run(g.speak_next())
        # Manually expire the cooldown.
        g._cooldown_until[ALERT_POTHOLE] = time.monotonic() - 1.0
        result = g.enqueue(ALERT_POTHOLE)
        self.assertTrue(result)

    def test_different_types_have_independent_cooldowns(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        run(g.speak_next())
        # COLLISION is a different type, not on cooldown.
        result = g.enqueue(ALERT_COLLISION)
        self.assertTrue(result)


# ---------------------------------------------------------------------------
# Custom messages
# ---------------------------------------------------------------------------

class CustomMessageTest(unittest.TestCase):

    def test_custom_message_used(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE, message="Watch out for that bump!")
        _, message = g.pop()
        self.assertEqual(message, "Watch out for that bump!")

    def test_default_message_when_none_given(self):
        g, _ = _guidance()
        g.enqueue(ALERT_COLLISION)
        _, message = g.pop()
        self.assertEqual(message, DEFAULT_MESSAGES[ALERT_COLLISION])

    def test_unknown_type_uses_type_as_message(self):
        g, _ = _guidance()
        g.enqueue("UNKNOWN_HAZARD")
        _, message = g.pop()
        self.assertEqual(message, "UNKNOWN_HAZARD")


# ---------------------------------------------------------------------------
# speak_next()
# ---------------------------------------------------------------------------

class SpeakNextTest(unittest.TestCase):

    def test_speak_next_calls_speaker(self):
        g, sp = _guidance()
        g.enqueue(ALERT_POTHOLE)
        spoken = run(g.speak_next())
        self.assertTrue(spoken)
        self.assertEqual(len(sp.calls), 1)
        text, voice = sp.calls[0]
        self.assertEqual(text, DEFAULT_MESSAGES[ALERT_POTHOLE])
        self.assertEqual(voice, vg.VOICE)

    def test_speak_next_returns_false_when_empty(self):
        g, _ = _guidance()
        spoken = run(g.speak_next())
        self.assertFalse(spoken)

    def test_speak_next_removes_from_queue(self):
        g, _ = _guidance()
        g.enqueue(ALERT_POTHOLE)
        run(g.speak_next())
        self.assertEqual(g.queue_size(), 0)

    def test_speak_next_sets_cooldown(self):
        g, _ = _guidance()
        g.enqueue(ALERT_COLLISION)
        run(g.speak_next())
        self.assertIn(ALERT_COLLISION, g._cooldown_until)
        self.assertGreater(g._cooldown_until[ALERT_COLLISION], time.monotonic())

    def test_speak_next_uses_correct_voice(self):
        sp = CapturingSpeaker()
        g = VoiceGuidance(voice="en-US-JennyNeural", speaker=sp)
        g.enqueue(ALERT_POTHOLE)
        run(g.speak_next())
        _, voice = sp.calls[0]
        self.assertEqual(voice, "en-US-JennyNeural")

    def test_speak_next_speaks_highest_priority(self):
        g, sp = _guidance()
        g.enqueue(ALERT_CLEAR)
        g.enqueue(ALERT_COLLISION)
        run(g.speak_next())
        text, _ = sp.calls[0]
        self.assertEqual(text, DEFAULT_MESSAGES[ALERT_COLLISION])

    def test_speak_next_custom_message_passed_to_speaker(self):
        g, sp = _guidance()
        g.enqueue(ALERT_POTHOLE, message="Road hazard at junction 4!")
        run(g.speak_next())
        text, _ = sp.calls[0]
        self.assertEqual(text, "Road hazard at junction 4!")


# ---------------------------------------------------------------------------
# run() loop
# ---------------------------------------------------------------------------

class RunLoopTest(unittest.TestCase):

    def test_run_loop_speaks_and_exits(self):
        """run() drains the queue and keeps polling; cancel after first speak."""
        sp = CapturingSpeaker()
        g = VoiceGuidance(speaker=sp)
        g.enqueue(ALERT_POTHOLE)
        g.enqueue(ALERT_COLLISION)

        async def _run_briefly():
            task = asyncio.create_task(g.run())
            # Give the loop enough time to drain both items.
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        asyncio.run(_run_briefly())
        # Both items should have been spoken, COLLISION first.
        self.assertEqual(len(sp.calls), 2)
        self.assertEqual(sp.calls[0][0], DEFAULT_MESSAGES[ALERT_COLLISION])
        self.assertEqual(sp.calls[1][0], DEFAULT_MESSAGES[ALERT_POTHOLE])


if __name__ == "__main__":
    unittest.main(verbosity=2)
