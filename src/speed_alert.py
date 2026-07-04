"""ForeSight V2V — High-speed vehicle detection.

Monitors peer telemetry for vehicles exceeding safe speed thresholds
within V2V broadcast range. Flags dangerously fast vehicles so trailing
and adjacent vehicles can take evasive action.

Speed tiers:
  WARNING  (>= HIGH_SPEED_WARN_KMH, default 100 km/h) — elevated, monitor
  CRITICAL (>= HIGH_SPEED_CRIT_KMH, default 140 km/h) — evasive action needed
"""

from __future__ import annotations

from spatial import haversine_m

HIGH_SPEED_WARN_KMH: float = 100.0
HIGH_SPEED_CRIT_KMH: float = 140.0
ALERT_RANGE_M: float = 300.0

TIER_WARNING  = "WARNING"
TIER_CRITICAL = "CRITICAL"


def speed_tier(speed_kmh: float,
               warn_kmh: float = HIGH_SPEED_WARN_KMH,
               crit_kmh: float = HIGH_SPEED_CRIT_KMH) -> str | None:
    """Return TIER_CRITICAL, TIER_WARNING, or None."""
    if speed_kmh >= crit_kmh:
        return TIER_CRITICAL
    if speed_kmh >= warn_kmh:
        return TIER_WARNING
    return None


def compute_high_speed_vehicles(
    peer_map,
    self_id: str,
    lat: float,
    lng: float,
    warn_kmh: float = HIGH_SPEED_WARN_KMH,
    crit_kmh: float = HIGH_SPEED_CRIT_KMH,
    range_m: float = ALERT_RANGE_M,
) -> list[dict]:
    """Return peers exceeding speed thresholds within range, sorted by speed descending.

    Result dict keys:
        vehicle_id  (str)   — peer device ID
        speed_kmh   (float) — peer reported speed
        distance_m  (float) — distance from ego vehicle
        tier        (str)   — TIER_WARNING or TIER_CRITICAL
    """
    results: list[dict] = []
    for entry in peer_map.entries():
        if entry["device_id"] == self_id:
            continue
        peer_speed = entry["speed_kmh"]
        tier = speed_tier(peer_speed, warn_kmh, crit_kmh)
        if tier is None:
            continue
        distance = haversine_m(lat, lng, entry["lat"], entry["lng"])
        if distance > range_m:
            continue
        results.append({
            "vehicle_id": entry["device_id"],
            "speed_kmh": round(peer_speed, 1),
            "distance_m": round(distance, 1),
            "tier": tier,
        })
    results.sort(key=lambda x: x["speed_kmh"], reverse=True)
    return results
