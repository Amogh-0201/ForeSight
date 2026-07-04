"""ForeSight V2V — blind spot detection.

Tracks V2V peer positions received via periodic telemetry heartbeats and
computes whether any peer falls within the driver's blind spot zones
(right-rear or left-rear). Peer positions update every TELEMETRY_INTERVAL_MS
and expire after PEER_TTL_MS with no refresh.

Blind spot zones (relative to vehicle heading):
  - RIGHT: bearing to peer is 70–150° clockwise from heading
  - LEFT:  bearing to peer is 70–150° counter-clockwise (210–290° clockwise)
  - "Directly ahead" (0–70°) and "directly behind" (150–210°) are NOT blind spots

`lateral_offset` is also exported so nodes can shift their broadcast position
to simulate travelling in the passing lane.
"""

from __future__ import annotations

import math
from typing import Any

from spatial import bearing_deg, haversine_m

_EARTH_R = 6_371_000.0

PEER_TTL_MS: int = 5_000              # drop peer with no update for 5 s
BLIND_SPOT_MAX_DIST_M: float = 50.0   # only alert within 50 m
BLIND_SPOT_ANGLE_MIN_DEG: float = 70.0   # inner edge of blind zone (° off heading)
BLIND_SPOT_ANGLE_MAX_DEG: float = 150.0  # outer edge (toward rear)


def lateral_offset(
    lat: float, lng: float, heading_deg: float, offset_m: float
) -> tuple[float, float]:
    """Shift a position `offset_m` metres perpendicular to `heading_deg`.

    Positive offset = right of heading (passing/overtaking lane).
    Uses a flat-earth approximation valid for small offsets (<< 1 km).
    """
    perp_rad = math.radians((heading_deg + 90.0) % 360.0)
    dlat = (offset_m * math.cos(perp_rad)) / _EARTH_R
    dlng = (offset_m * math.sin(perp_rad)) / (_EARTH_R * math.cos(math.radians(lat)))
    return lat + math.degrees(dlat), lng + math.degrees(dlng)


class PeerMap:
    """TTL-based map of V2V peer vehicle positions, keyed by device_id.

    Updated from every received V2V packet so the entry reflects the peer's
    last known location. Entries expire after PEER_TTL_MS so vehicles that go
    out of range stop triggering alerts (self-healing, same pattern as
    EmergencyMap).
    """

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}

    def update(
        self,
        device_id: str,
        lat: float,
        lng: float,
        speed_kmh: float,
        heading_deg: float,
        now_ms: int,
    ) -> None:
        self._entries[device_id] = {
            "device_id": device_id,
            "lat": lat,
            "lng": lng,
            "speed_kmh": speed_kmh,
            "heading_deg": heading_deg,
            "last_seen_ms": now_ms,
        }

    def sweep_expired(self, now_ms: int) -> list[str]:
        """Remove entries not refreshed within PEER_TTL_MS. Returns removed ids."""
        stale = [
            did for did, e in self._entries.items()
            if now_ms - e["last_seen_ms"] > PEER_TTL_MS
        ]
        for did in stale:
            del self._entries[did]
        return stale

    def entries(self):
        return iter(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)


def compute_blind_spot_vehicles(
    peer_map: PeerMap,
    my_id: str,
    my_lat: float,
    my_lng: float,
    my_heading: float,
) -> list[dict[str, Any]]:
    """Return a list of peer vehicles currently in this vehicle's blind spot zones.

    Each entry: {"vehicle_id", "distance_m", "side" ("RIGHT"|"LEFT"), "rel_angle_deg"}.
    rel_angle_deg is positive for right, negative for left.
    Returns empty list when all zones are clear.
    """
    results = []
    for entry in peer_map.entries():
        if entry["device_id"] == my_id:
            continue
        dist = haversine_m(my_lat, my_lng, entry["lat"], entry["lng"])
        if dist > BLIND_SPOT_MAX_DIST_M:
            continue

        brg = bearing_deg(my_lat, my_lng, entry["lat"], entry["lng"])
        rel = (brg - my_heading + 360.0) % 360.0

        in_right = BLIND_SPOT_ANGLE_MIN_DEG <= rel <= BLIND_SPOT_ANGLE_MAX_DEG
        in_left = (360.0 - BLIND_SPOT_ANGLE_MAX_DEG) <= rel <= (360.0 - BLIND_SPOT_ANGLE_MIN_DEG)

        if in_right or in_left:
            angle = rel if rel <= 180.0 else rel - 360.0
            results.append({
                "vehicle_id": entry["device_id"],
                "distance_m": round(dist, 1),
                "side": "RIGHT" if in_right else "LEFT",
                "rel_angle_deg": round(angle, 1),
            })

    return results
