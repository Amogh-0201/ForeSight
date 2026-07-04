"""
braking_alert.py
-----------------
Localized "Sudden Braking / Chain-Reaction Collision" alert logic for the
V2V mesh prototype.

Design contract (mirrors emergency.py):
    * Pure geometry only (haversine distance + great-circle bearing).
    * ZERO network I/O. This module never touches ESP-NOW, sockets, queues,
      or the audio subsystem — it only consumes already-parsed hazard
      tokens and returns a plain dict (or None) for the caller to act on.
    * No side effects / no global mutable state outside HazardMap instances
      the caller owns. Deterministic given (hazard_map, my_lat, my_lng,
      my_heading) at call time.

Upstream data flow (for context, not implemented here):
    ESP32 detects hard braking -> system_alert_level = 2 -> broadcasts
    {"sensors": {"hard_braking_detected": true}, ...} over ESP-NOW ->
    receiving Pi5 node parses JSON -> calls HazardMap.update(...) ->
    every status tick, caller calls compute_braking_alert(...) to decide
    whether to fire the audio alert.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from spatial import bearing_deg, haversine_m

# --------------------------------------------------------------------------
# Tunables
# --------------------------------------------------------------------------
# How long a braking hazard token stays "hot" before we consider it stale
# and drop it. Hard-braking events are transient (a few seconds of hard
# deceleration), so this TTL is intentionally shorter than an ambulance
# presence token.
HAZARD_TTL_MS: int = 5_000

# We only care about braking cars close enough to matter for a
# chain-reaction warning. Shorter than EMERGENCY_LOOKAHEAD_M because this
# is about immediate stopping distance, not "get out of the way early".
BRAKING_LOOKAHEAD_M: float = 150.0

# The braking vehicle must be roughly ahead of us (not beside/behind) to be
# relevant. This is the half-angle of the forward cone, centered on our own
# heading, used against the *bearing to the hazard*.
IN_FRONT_CONE_DEG: float = 70.0

# The braking vehicle's own heading must be roughly aligned with ours —
# i.e., it's traveling in the same direction/lane group, not oncoming or
# crossing traffic. Tighter than emergency.py's tolerance because braking
# relevance is lane-specific, not "clear a path" broad.
SAME_HEADING_TOL_DEG: float = 45.0


def _angle_diff(a: float, b: float) -> float:
    """Smallest signed->absolute difference between two compass angles (deg)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _now_ms() -> int:
    """Monotonic-ish wall clock in milliseconds, used for TTL bookkeeping."""
    return int(time.time() * 1000)


class HazardMap:
    """
    In-memory table of active braking hazard tokens broadcast by nearby
    vehicles over the V2V mesh.

    Keyed by vehicle_id so repeated broadcasts from the same ESP32 simply
    refresh the token's timestamp/position rather than piling up entries.

    This class does NOT touch the network. The caller is responsible for
    parsing the incoming ESP-NOW JSON payload and calling `update()` with
    plain Python values.
    """

    def __init__(self, ttl_ms: int = HAZARD_TTL_MS) -> None:
        self._ttl_ms = ttl_ms
        # vehicle_id -> hazard token
        self._hazards: dict[str, dict[str, Any]] = {}

    def update(
        self,
        vehicle_id: str,
        lat: float,
        lng: float,
        heading: float,
        speed_kmh: float,
        system_alert_level: int,
        hard_braking_detected: bool,
        now_ms: Optional[int] = None,
    ) -> None:
        """
        Insert or refresh a hazard token for `vehicle_id`.

        Only alert_level >= 2 with hard_braking_detected True is worth
        tracking as a "sudden braking" hazard — anything else is noise for
        this module's purposes and is ignored (not stored).

        `now_ms` is normally left as None (real wall-clock time is used).
        Tests pass an explicit value so TTL/expiration behavior is
        deterministic and doesn't require a real `time.sleep()`.
        """
        if system_alert_level < 2 or not hard_braking_detected:
            return

        self._hazards[vehicle_id] = {
            "vehicle_id": vehicle_id,
            "lat": lat,
            "lng": lng,
            "heading": heading,
            "speed_kmh": speed_kmh,
            "system_alert_level": system_alert_level,
            "hard_braking_detected": hard_braking_detected,
            "ts_ms": now_ms if now_ms is not None else _now_ms(),
        }

    def sweep_expired(self, now_ms: Optional[int] = None) -> None:
        """
        Drop hazard tokens older than the TTL. Call once per status tick.

        This is the map's self-healing routine: a braking event is only
        relevant for a few seconds, so without this, a hazard token would
        keep triggering alerts long after the other vehicle has already
        stopped braking (or driven out of relevance). `now_ms` is injectable
        for deterministic testing, same as `update()`.
        """
        now = now_ms if now_ms is not None else _now_ms()
        stale = [
            vid
            for vid, token in self._hazards.items()
            if now - token["ts_ms"] > self._ttl_ms
        ]
        for vid in stale:
            del self._hazards[vid]

    # Backward-compatible alias — some earlier call sites use `prune()`.
    prune = sweep_expired

    def active_hazards(self) -> list[dict[str, Any]]:
        """
        Return all currently non-stale hazard tokens.

        Sweeps first so callers always see a fresh view without needing to
        remember to call sweep_expired() themselves.
        """
        self.sweep_expired()
        return list(self._hazards.values())

    def __len__(self) -> int:
        return len(self._hazards)


def compute_braking_alert(
    hazard_map: HazardMap,
    my_lat: float,
    my_lng: float,
    my_heading: float,
) -> Optional[dict[str, Any]]:
    """
    Evaluate the HazardMap against the host vehicle's current position and
    heading, and return a single localized braking alert if warranted.

    An alert is returned ONLY IF, for some tracked hazard:
        1. distance(host, hazard) <= BRAKING_LOOKAHEAD_M
        2. the hazard is IN FRONT of the host (bearing-to-hazard falls
           within IN_FRONT_CONE_DEG of the host's own heading)
        3. the hazard vehicle is traveling the SAME DIRECTION as the host
           (heading difference within SAME_HEADING_TOL_DEG)

    If multiple hazards qualify, the closest one wins — that's the one
    most relevant to an imminent chain-reaction risk.

    Returns None if no hazard qualifies (including an empty/expired map).
    This function performs no I/O and mutates nothing outside HazardMap's
    own pruning of stale entries.
    """
    candidates: list[dict[str, Any]] = []

    for token in hazard_map.active_hazards():
        distance_m = haversine_m(my_lat, my_lng, token["lat"], token["lng"])

        # Condition 1: within lookahead range.
        if distance_m > BRAKING_LOOKAHEAD_M:
            continue

        # Condition 2: hazard is in front of us, not beside/behind.
        # Bearing FROM us TO the hazard vehicle, compared against our own
        # heading — if that angle is small, the hazard sits ahead of us.
        bearing_to_hazard = bearing_deg(my_lat, my_lng, token["lat"], token["lng"])
        front_angle = _angle_diff(bearing_to_hazard, my_heading)
        if front_angle > IN_FRONT_CONE_DEG:
            continue

        # Condition 3: hazard vehicle is heading the same direction as us
        # (same lane group), not oncoming or crossing traffic.
        heading_diff = _angle_diff(token["heading"], my_heading)
        if heading_diff > SAME_HEADING_TOL_DEG:
            continue

        candidates.append(
            {
                "vehicle_id": token["vehicle_id"],
                "distance_m": distance_m,
                "bearing_to_hazard_deg": bearing_to_hazard,
                "front_angle_deg": front_angle,
                "heading_diff_deg": heading_diff,
                "hazard_speed_kmh": token["speed_kmh"],
                "system_alert_level": token["system_alert_level"],
            }
        )

    if not candidates:
        return None

    # Closest qualifying hazard is the most actionable one for an
    # audio-only, display-free alert.
    nearest = min(candidates, key=lambda c: c["distance_m"])

    return {
        "type": "SUDDEN_BRAKING",
        "vehicle_id": nearest["vehicle_id"],
        "distance_m": round(nearest["distance_m"], 1),
        "bearing_to_hazard_deg": round(nearest["bearing_to_hazard_deg"], 1),
        "heading_diff_deg": round(nearest["heading_diff_deg"], 1),
        "hazard_speed_kmh": nearest["hazard_speed_kmh"],
        "system_alert_level": nearest["system_alert_level"],
        "message": "Sudden braking detected ahead - reduce speed",
    }