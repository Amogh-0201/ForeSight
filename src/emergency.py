"""ForeSight V2V — emergency vehicle routing and lane clearance.

When an ambulance broadcasts its position (emergency_status.is_ambulance=True),
nearby vehicles track it in an EmergencyMap and compute two types of alert:

  - Emergency routing alert: ambulance is on the network within
    EMERGENCY_LOOKAHEAD_M. Notify the driver an emergency vehicle is nearby.

  - Lane clearance instruction: ambulance is directly behind, travelling the
    same direction, faster, and within LANE_CLEAR_LOOKBACK_M. Explicit yield.

Both computations are pure geometry over the local EmergencyMap — no network
I/O, no side effects. The node layer calls these every status tick and pushes
the results into the dashboard snapshot.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from spatial import bearing_deg, haversine_m

# Tunables — kept here rather than protocol.py because they belong to this
# feature's logic, not to the wire format.
AMBULANCE_TTL_MS: int = 8_000       # drop stale entry after 8 s with no fresh packet
EMERGENCY_LOOKAHEAD_M: float = 300  # alert if any ambulance is within 300 m
LANE_CLEAR_LOOKBACK_M: float = 200  # lane-clearance trigger distance (ambulance behind)
SAME_HEADING_TOL_DEG: float = 60.0  # headings within this = travelling same direction


def _angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two compass bearings (0-180 deg)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


class EmergencyMap:
    """Tracks ambulance vehicles heard via V2V — keyed by ambulance device_id.

    Entries expire after AMBULANCE_TTL_MS with no fresh packet so a vehicle
    that leaves the area stops triggering alerts automatically (self-healing).
    """

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}

    def update(
        self,
        ambulance_id: str,
        lat: float,
        lng: float,
        speed_kmh: float,
        heading_deg: float,
        now_ms: int,
    ) -> None:
        self._entries[ambulance_id] = {
            "ambulance_id": ambulance_id,
            "lat": lat,
            "lng": lng,
            "speed_kmh": speed_kmh,
            "heading_deg": heading_deg,
            "last_seen_ms": now_ms,
        }

    def sweep_expired(self, now_ms: int) -> list[str]:
        """Remove entries not refreshed within AMBULANCE_TTL_MS."""
        stale = [
            aid for aid, e in self._entries.items()
            if now_ms - e["last_seen_ms"] > AMBULANCE_TTL_MS
        ]
        for aid in stale:
            del self._entries[aid]
        return stale

    def entries(self):
        return iter(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)


def compute_emergency_alert(
    emergency_map: EmergencyMap,
    my_lat: float,
    my_lng: float,
) -> Optional[dict[str, Any]]:
    """Return an alert if any known ambulance is within EMERGENCY_LOOKAHEAD_M.

    Picks the closest ambulance regardless of direction — the driver simply
    needs to know an emergency vehicle is in the area.

    Returns: {"ambulance_id", "distance_m", "ambulance_speed_kmh"} or None.
    """
    best: Optional[dict[str, Any]] = None
    best_dist = float("inf")
    for entry in emergency_map.entries():
        dist = haversine_m(my_lat, my_lng, entry["lat"], entry["lng"])
        if dist <= EMERGENCY_LOOKAHEAD_M and dist < best_dist:
            best_dist = dist
            best = {
                "ambulance_id": entry["ambulance_id"],
                "distance_m": round(dist, 1),
                "ambulance_speed_kmh": entry["speed_kmh"],
            }
    return best


def compute_lane_clearance(
    emergency_map: EmergencyMap,
    my_lat: float,
    my_lng: float,
    my_heading: float,
    my_speed_kmh: float,
) -> Optional[dict[str, Any]]:
    """Return a lane-clearance instruction if an ambulance is approaching from behind.

    Four conditions must all hold:
      1. Ambulance is within LANE_CLEAR_LOOKBACK_M.
      2. Ambulance is behind us: bearing from me to it ≈ opposite of my heading.
      3. Same direction of travel: headings within SAME_HEADING_TOL_DEG.
      4. Ambulance is faster: relative closing speed > 0 (it will overtake).

    Returns: {"ambulance_id", "distance_m", "eta_s", "instruction"} or None.
    """
    best: Optional[dict[str, Any]] = None
    best_dist = float("inf")

    for entry in emergency_map.entries():
        dist = haversine_m(my_lat, my_lng, entry["lat"], entry["lng"])
        if dist > LANE_CLEAR_LOOKBACK_M:
            continue

        # Condition 2: ambulance is behind me.
        brg_to_amb = bearing_deg(my_lat, my_lng, entry["lat"], entry["lng"])
        behind = (my_heading + 180.0) % 360.0
        if _angle_diff(brg_to_amb, behind) > 90.0:
            continue  # ambulance is ahead of or beside us

        # Condition 3: same direction of travel.
        if _angle_diff(entry["heading_deg"], my_heading) > SAME_HEADING_TOL_DEG:
            continue

        # Condition 4: ambulance will overtake.
        rel_speed_ms = (entry["speed_kmh"] - my_speed_kmh) / 3.6
        if rel_speed_ms <= 0:
            continue

        eta_s = dist / rel_speed_ms
        if eta_s < 0.5:
            continue  # ambulance already alongside/past — no useful clearance window
        if dist < best_dist:
            best_dist = dist
            best = {
                "ambulance_id": entry["ambulance_id"],
                "distance_m": round(dist, 1),
                "eta_s": round(eta_s, 1),
                "instruction": "CLEAR LANE",
            }

    return best
