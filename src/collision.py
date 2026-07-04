"""ForeSight V2V — forward collision warning (FCW).

Uses the existing PeerMap (populated by periodic telemetry heartbeats) to
detect when this vehicle is on a closing course with a slower vehicle ahead.

A collision warning fires when ALL four conditions hold:
  1. Peer is within COLLISION_MAX_DIST_M ahead.
  2. Peer lies inside a narrow forward cone (bearing within COLLISION_FORWARD_CONE_DEG
     of the ego vehicle's heading).
  3. Ego is faster than the peer (positive closing speed).
  4. Time-To-Collision (TTC = distance / closing_speed_ms) < COLLISION_TTC_THRESHOLD_S.

Results are sorted by TTC so the most urgent vehicle is always first.
No network I/O — pure geometry over the caller's PeerMap snapshot.
"""

from __future__ import annotations

from typing import Any

from spatial import bearing_deg, haversine_m

COLLISION_FORWARD_CONE_DEG: float = 30.0   # ±30° of heading counts as "directly ahead"
COLLISION_MAX_DIST_M: float = 100.0        # do not evaluate beyond 100 m
COLLISION_TTC_THRESHOLD_S: float = 4.0     # warn when TTC drops below this


def _angle_diff(a: float, b: float) -> float:
    """Smallest unsigned difference between two compass bearings (0–180°)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def compute_collision_warnings(
    peer_map,
    my_id: str,
    my_lat: float,
    my_lng: float,
    my_heading: float,
    my_speed_kmh: float,
) -> list[dict[str, Any]]:
    """Return a list of forward collision warnings, most urgent first.

    Each entry: {"vehicle_id", "distance_m", "ttc_s", "closing_speed_kmh"}.
    Returns an empty list when no imminent collision is detected.
    """
    results = []

    for entry in peer_map.entries():
        if entry["device_id"] == my_id:
            continue

        dist = haversine_m(my_lat, my_lng, entry["lat"], entry["lng"])
        if dist > COLLISION_MAX_DIST_M or dist < 0.5:
            continue

        # Condition 2: peer must lie within the forward cone.
        brg = bearing_deg(my_lat, my_lng, entry["lat"], entry["lng"])
        if _angle_diff(brg, my_heading) > COLLISION_FORWARD_CONE_DEG:
            continue

        # Condition 3: ego must be closing in (positive relative speed).
        closing_ms = (my_speed_kmh - entry["speed_kmh"]) / 3.6
        if closing_ms <= 0.0:
            continue

        # Condition 4: TTC must be below the warning threshold.
        ttc = round(dist / closing_ms, 2)
        if ttc >= COLLISION_TTC_THRESHOLD_S:
            continue

        results.append({
            "vehicle_id": entry["device_id"],
            "distance_m": round(dist, 1),
            "ttc_s": ttc,
            "closing_speed_kmh": round(closing_ms * 3.6, 1),
        })

    # Most urgent (lowest TTC) first.
    results.sort(key=lambda x: x["ttc_s"])
    return results
