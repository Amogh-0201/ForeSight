"""ForeSight V2V — Alert Throttling layer.

Manages driver cognitive load by ensuring only the most critical threat is
displayed at any moment. Uses a Max-Heap priority queue to rank concurrent
alerts by severity and per-severity UI cooldown timers to lock the display
after high-priority events, suppressing lower-priority alerts (e.g. potholes)
during emergencies (e.g. hard braking or collision warnings).

Priority levels (higher = more critical):
  100  COLLISION_WARNING   — imminent collision risk
   90  HARD_BRAKING        — vehicle ahead braking suddenly
   80  AMBULANCE           — emergency vehicle approaching
   70  LANE_CLEARANCE      — yield lane to ambulance behind
   50  POTHOLE_CONFIRMED   — consensus-confirmed road hazard
   40  BLIND_SPOT          — peer vehicle in blind zone
   30  POTHOLE_PENDING     — unconfirmed pothole (1-2 reporters only)

Suppression tiers:
  CRITICAL  (priority >= 80) — suppresses ATTENTION and MINOR
  ATTENTION (priority 40-79) — suppresses MINOR
  MINOR     (priority < 40)  — suppresses nothing
"""

from __future__ import annotations

import heapq
import time
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Alert type constants
# ---------------------------------------------------------------------------

ALERT_COLLISION         = "COLLISION_WARNING"
ALERT_HARD_BRAKING      = "HARD_BRAKING"
ALERT_AMBULANCE         = "AMBULANCE"
ALERT_LANE_CLEARANCE    = "LANE_CLEARANCE"
ALERT_POTHOLE_CONFIRMED = "POTHOLE_CONFIRMED"
ALERT_BLIND_SPOT        = "BLIND_SPOT"
ALERT_POTHOLE_PENDING   = "POTHOLE_PENDING"

# ---------------------------------------------------------------------------
# Priority scores (higher = more critical; max-heap pops highest first)
# ---------------------------------------------------------------------------

ALERT_PRIORITY: dict[str, int] = {
    ALERT_COLLISION:          100,
    ALERT_HARD_BRAKING:        90,
    ALERT_AMBULANCE:           80,
    ALERT_LANE_CLEARANCE:      70,
    ALERT_POTHOLE_CONFIRMED:   50,
    ALERT_BLIND_SPOT:          40,
    ALERT_POTHOLE_PENDING:     30,
}

# ---------------------------------------------------------------------------
# UI lock durations (seconds the display locks after an alert surfaces)
# ---------------------------------------------------------------------------

UI_LOCK_S: dict[str, float] = {
    ALERT_COLLISION:           8.0,
    ALERT_HARD_BRAKING:       10.0,
    ALERT_AMBULANCE:          12.0,
    ALERT_LANE_CLEARANCE:     10.0,
    ALERT_POTHOLE_CONFIRMED:   5.0,
    ALERT_BLIND_SPOT:          5.0,
    ALERT_POTHOLE_PENDING:     3.0,
}
DEFAULT_LOCK_S = 5.0

# ---------------------------------------------------------------------------
# Alert TTL (seconds a submitted alert stays valid in the heap)
# ---------------------------------------------------------------------------

ALERT_TTL_S: dict[str, float] = {
    ALERT_COLLISION:           5.0,
    ALERT_HARD_BRAKING:        8.0,
    ALERT_AMBULANCE:          15.0,
    ALERT_LANE_CLEARANCE:     15.0,
    ALERT_POTHOLE_CONFIRMED:  30.0,
    ALERT_BLIND_SPOT:          6.0,
    ALERT_POTHOLE_PENDING:    10.0,
}
DEFAULT_TTL_S = 10.0

# ---------------------------------------------------------------------------
# Suppression tiers
# ---------------------------------------------------------------------------

TIER_CRITICAL  = "CRITICAL"   # priority >= 80
TIER_ATTENTION = "ATTENTION"  # priority 40-79
TIER_MINOR     = "MINOR"      # priority < 40

TIER_SUPPRESSES: dict[str, frozenset[str]] = {
    TIER_CRITICAL:  frozenset({TIER_ATTENTION, TIER_MINOR}),
    TIER_ATTENTION: frozenset({TIER_MINOR}),
    TIER_MINOR:     frozenset(),
}


def alert_tier(alert_type: str) -> str:
    """Return the suppression tier for an alert type."""
    p = ALERT_PRIORITY.get(alert_type, 0)
    if p >= 80:
        return TIER_CRITICAL
    if p >= 40:
        return TIER_ATTENTION
    return TIER_MINOR


# ---------------------------------------------------------------------------
# AlertThrottler
# ---------------------------------------------------------------------------

class AlertThrottler:
    """Max-Heap priority queue with UI cooldown timers for driver alert throttling.

    Heap entries: (-priority, seq, alert_type, expires_at, payload)
    Negated priority turns Python's min-heap into a max-heap so the most
    critical alert always sits at position 0.

    Public API:
        submit(alert_type, payload, now_s)  — push an alert onto the heap
        tick(now_s)                         — surface the best alert; returns active dict or None
        active_alert                        — property: currently displayed alert or None
        is_ui_locked(alert_type, now_s)     — True if this type's lock is still active
        heap_size()                         — entries in heap (includes stale)
        clear()                             — reset all state

    Active alert dict keys:
        alert_type  (str)  — one of the ALERT_* constants
        priority    (int)  — numeric priority score
        tier        (str)  — TIER_CRITICAL / TIER_ATTENTION / TIER_MINOR
        payload     (Any)  — caller-supplied metadata (distance, vehicle_id, etc.)
    """

    def __init__(self) -> None:
        self._heap: list[tuple] = []
        self._seq: int = 0
        self._ui_lock_until: dict[str, float] = {}
        self._active: Optional[dict] = None

    # -- public interface ------------------------------------------------------

    def submit(
        self,
        alert_type: str,
        payload: Optional[Any] = None,
        now_s: Optional[float] = None,
    ) -> bool:
        """Push an alert onto the priority queue.

        Always accepted; duplicate types are harmless and pruned in tick().
        Returns True always (kept for API symmetry with VoiceGuidance.enqueue).
        """
        t = self._ts(now_s)
        priority = ALERT_PRIORITY.get(alert_type, 0)
        ttl = ALERT_TTL_S.get(alert_type, DEFAULT_TTL_S)
        heapq.heappush(self._heap, (-priority, self._seq, alert_type, t + ttl, payload))
        self._seq += 1
        return True

    def tick(self, now_s: Optional[float] = None) -> Optional[dict]:
        """Surface the highest-priority non-suppressed alert.

        Call once per status-loop iteration (every ~100 ms).

        Logic:
          1. If active alert's UI lock has expired, clear it.
          2. Drain expired and UI-locked entries from the heap top.
          3. If the top candidate is suppressed by the active tier, leave it
             in the heap and return the current active (or None).
          4. If the top candidate has higher priority than the active, pop it,
             start its UI lock, and make it the new active.
          5. Return the active alert dict, or None.
        """
        t = self._ts(now_s)

        # Step 1: expire active alert when its UI lock lapses.
        if self._active is not None:
            if self._ui_lock_until.get(self._active["alert_type"], 0.0) <= t:
                self._active = None

        active_priority = self._active["priority"] if self._active else -1
        active_tier = alert_tier(self._active["alert_type"]) if self._active else None
        suppressed_tiers = TIER_SUPPRESSES.get(active_tier, frozenset()) if active_tier else frozenset()

        # Steps 2-4: scan heap top.
        while self._heap:
            neg_pri, seq, alert_type, expires_at, payload = self._heap[0]

            # Step 2a: discard expired entries.
            if expires_at <= t:
                heapq.heappop(self._heap)
                continue

            # Step 2b: discard entries whose type is currently UI-locked.
            if self._ui_lock_until.get(alert_type, 0.0) > t:
                heapq.heappop(self._heap)
                continue

            candidate_tier = alert_tier(alert_type)
            candidate_priority = -neg_pri

            # Step 3: top is suppressed by active tier — leave in heap, stop.
            if candidate_tier in suppressed_tiers:
                break

            # Step 4a: top is not better than current active — nothing to do.
            if candidate_priority <= active_priority:
                break

            # Step 4b: better candidate found — surface it.
            heapq.heappop(self._heap)
            lock_s = UI_LOCK_S.get(alert_type, DEFAULT_LOCK_S)
            self._ui_lock_until[alert_type] = t + lock_s
            self._active = {
                "alert_type": alert_type,
                "priority": candidate_priority,
                "tier": candidate_tier,
                "payload": payload,
            }
            break

        return self._active

    def is_ui_locked(self, alert_type: str, now_s: Optional[float] = None) -> bool:
        """True if this alert type's display lock is still active."""
        return self._ui_lock_until.get(alert_type, 0.0) > self._ts(now_s)

    def heap_size(self) -> int:
        """Number of entries currently in the heap (includes stale entries)."""
        return len(self._heap)

    def clear(self) -> None:
        """Reset heap, active alert, and all UI locks."""
        self._heap.clear()
        self._active = None
        self._ui_lock_until.clear()
        self._seq = 0

    @property
    def active_alert(self) -> Optional[dict]:
        """The currently displayed alert dict, or None."""
        return self._active

    # -- internal helpers ------------------------------------------------------

    def _ts(self, now_s: Optional[float]) -> float:
        return now_s if now_s is not None else time.monotonic()
