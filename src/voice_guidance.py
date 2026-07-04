"""ForeSight V2V — Voice guidance layer.

Vocalizes driver alerts using edge-tts (Microsoft Edge Neural TTS).
Alerts are priority-queued, deduplicated per type, and subject to per-type
cooldowns so the driver is not overwhelmed during multi-alert scenarios.

Priority ordering (lower = higher urgency):
  1  COLLISION_WARNING  — imminent collision risk
  2  AMBULANCE          — yield to emergency vehicle
  3  HARD_BRAKING       — vehicle ahead stopping suddenly
  4  POTHOLE_AHEAD      — road hazard detected
  5  BLIND_SPOT         — vehicle in blind zone
  6  CLEAR_PATH         — informational safe-path confirmation
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable, Optional

log = logging.getLogger(__name__)

VOICE = "en-GB-RyanNeural"

ALERT_COLLISION   = "COLLISION_WARNING"
ALERT_AMBULANCE   = "AMBULANCE"
ALERT_HARD_BRAKING = "HARD_BRAKING"
ALERT_POTHOLE     = "POTHOLE_AHEAD"
ALERT_BLIND_SPOT  = "BLIND_SPOT"
ALERT_CLEAR       = "CLEAR_PATH"

# Lower number = higher priority
ALERT_PRIORITY: dict[str, int] = {
    ALERT_COLLISION:    1,
    ALERT_AMBULANCE:    2,
    ALERT_HARD_BRAKING: 3,
    ALERT_POTHOLE:      4,
    ALERT_BLIND_SPOT:   5,
    ALERT_CLEAR:        6,
}

# Seconds before the same alert type may fire again
ALERT_COOLDOWN_S: dict[str, float] = {
    ALERT_COLLISION:    5.0,
    ALERT_AMBULANCE:   10.0,
    ALERT_HARD_BRAKING: 8.0,
    ALERT_POTHOLE:     15.0,
    ALERT_BLIND_SPOT:  10.0,
    ALERT_CLEAR:       30.0,
}

DEFAULT_MESSAGES: dict[str, str] = {
    ALERT_COLLISION:    "Warning! Collision risk ahead. Take evasive action now.",
    ALERT_AMBULANCE:    "Ambulance approaching. Clear the lane immediately.",
    ALERT_HARD_BRAKING: "Vehicle ahead is braking hard. Reduce speed now.",
    ALERT_POTHOLE:      "Pothole detected ahead. Prepare for impact.",
    ALERT_BLIND_SPOT:   "Vehicle in blind spot. Do not change lanes.",
    ALERT_CLEAR:        "Path clear. Safe driving.",
}

SpeakerFn = Callable[[str, str], Awaitable[None]]


async def _synthesize_and_play(text: str, voice: str = VOICE) -> None:
    """Synthesize text via edge-tts and stream audio directly to ffplay stdin.

    Avoids temp files entirely: edge-tts audio chunks pipe straight into ffplay.
    Best-effort: errors are logged and swallowed so the node never crashes.
    Requires ffplay (part of ffmpeg) in PATH.
    """
    try:
        import edge_tts  # lazy import — non-voice paths pay no import cost
        communicate = edge_tts.Communicate(text, voice)
        proc = await asyncio.create_subprocess_exec(
            "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-i", "pipe:0",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                proc.stdin.write(chunk["data"])
        proc.stdin.close()
        await proc.wait()
    except Exception as exc:  # never crash the node over audio
        log.warning("voice guidance failed: %s", exc)


class VoiceGuidance:
    """Priority-queued, cooldown-gated voice alert system.

    ``enqueue()`` is synchronous and safe to call from any coroutine.
    ``speak_next()`` and ``run()`` are coroutines for the asyncio event loop.
    """

    def __init__(
        self,
        voice: str = VOICE,
        speaker: Optional[SpeakerFn] = None,
    ) -> None:
        self._voice = voice
        self._speaker: SpeakerFn = speaker or _synthesize_and_play
        self._cooldown_until: dict[str, float] = {}
        self._queue: list[tuple[int, str, str]] = []  # (priority, alert_type, message)
        self._queued_types: set[str] = set()

    # -- queue interface -------------------------------------------------------

    def enqueue(self, alert_type: str, message: Optional[str] = None) -> bool:
        """Add an alert to the queue.

        Returns True if accepted, False if the type is on cooldown or already queued.
        A custom ``message`` overrides the default for this alert type.
        """
        if self.is_on_cooldown(alert_type):
            return False
        if alert_type in self._queued_types:
            return False
        msg = message or DEFAULT_MESSAGES.get(alert_type, alert_type)
        priority = ALERT_PRIORITY.get(alert_type, 99)
        self._queue.append((priority, alert_type, msg))
        self._queue.sort(key=lambda x: x[0])
        self._queued_types.add(alert_type)
        return True

    def peek(self) -> Optional[tuple[str, str]]:
        """Return (alert_type, message) of the highest-priority pending alert without removing it."""
        if not self._queue:
            return None
        _, alert_type, message = self._queue[0]
        return alert_type, message

    def pop(self) -> Optional[tuple[str, str]]:
        """Remove and return (alert_type, message) of the highest-priority pending alert."""
        if not self._queue:
            return None
        _, alert_type, message = self._queue.pop(0)
        self._queued_types.discard(alert_type)
        return alert_type, message

    def is_on_cooldown(self, alert_type: str) -> bool:
        """True if this alert type was spoken recently and its cooldown has not expired."""
        return self._cooldown_until.get(alert_type, 0.0) > time.monotonic()

    def queue_size(self) -> int:
        """Number of alerts currently waiting in the queue."""
        return len(self._queue)

    # -- async speaker ---------------------------------------------------------

    async def speak_next(self) -> bool:
        """Dequeue and speak the highest-priority alert.

        Sets the cooldown for that alert type and calls the speaker.
        Returns True if something was spoken, False if the queue was empty.
        """
        item = self.pop()
        if item is None:
            return False
        alert_type, message = item
        cooldown = ALERT_COOLDOWN_S.get(alert_type, 10.0)
        self._cooldown_until[alert_type] = time.monotonic() + cooldown
        await self._speaker(message, self._voice)
        return True

    async def run(self) -> None:
        """Continuous speaker loop — attach as an asyncio task inside a node lifecycle."""
        while True:
            if self._queue:
                await self.speak_next()
            else:
                await asyncio.sleep(0.1)
