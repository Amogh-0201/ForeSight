"""ForeSight V2V — Trajectory prediction for collision avoidance.

Predicts the future path of a peer vehicle using dead reckoning (constant
heading, constant speed) and calculates an avoidance maneuver for the
receiving vehicle if the predicted path poses a risk.
"""

from __future__ import annotations

import math
from typing import Optional


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two coordinates, in metres."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * 6_371_000.0 * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Initial compass bearing (0-360, 0 = North) from point 1 to point 2."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dlmb = math.radians(lng2 - lng1)
    y = math.sin(dlmb) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlmb)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def predict_trajectory(
    lat: float,
    lng: float,
    speed_kmh: float,
    heading_deg: float,
    horizon_s: float = 10.0,
    interval_s: float = 1.0,
) -> list[tuple[float, float, float, int]]:
    """Predict future positions using dead reckoning (constant heading, constant speed).

    Returns list of (lat, lng, speed_kmh, timestamp_ms) for each future step.
    Each step advances by interval_s seconds from the previous position.
    """
    points = []
    speed_ms = speed_kmh * 1000.0 / 3600.0
    heading_rad = math.radians(heading_deg)
    dist_per_step_m = speed_ms * interval_s  # fixed per-step distance

    flat = lat
    flng = lng

    for step in range(int(horizon_s / interval_s)):
        mx = 111_111.0 * math.cos(math.radians(flat))
        lat_next = flat + (dist_per_step_m * math.cos(heading_rad)) / 111_111.0
        lng_next = flng + (dist_per_step_m * math.sin(heading_rad)) / mx

        dt_ms = int((step + 1) * interval_s * 1000)
        points.append((lat_next, lng_next, speed_kmh, dt_ms))
        flat, flng = lat_next, lng_next

    return points


def calculate_avoidance(
    target_lat: float,
    target_lng: float,
    target_speed: float,
    target_heading: float,
    receiver_lat: float,
    receiver_lng: float,
    receiver_heading: float,
    lane_width_m: float = 3.5,
    time_horizon_s: float = 8.0,
) -> Optional[dict]:
    """Calculate a collision avoidance maneuver for the receiving vehicle.

    Returns a dict with avoidance direction, distance, and trajectory points if
    the target's predicted path comes within 3 lane-widths of the receiver at
    an angle within 45° of the receiver's heading. Returns None if no risk.
    """
    predicted = predict_trajectory(target_lat, target_lng, target_speed, target_heading, time_horizon_s)

    if not predicted:
        return None

    for pred_lat, pred_lng, _pred_speed, time_ahead_ms in predicted:
        dist_m = haversine_m(receiver_lat, receiver_lng, pred_lat, pred_lng)
        brg = bearing_deg(receiver_lat, receiver_lng, pred_lat, pred_lng)

        # Signed angle: positive = target is to the right of receiver's heading.
        signed = (brg - receiver_heading + 180.0) % 360.0 - 180.0
        angle_diff = abs(signed)

        if dist_m < lane_width_m * 3 and angle_diff < 45:
            avoidance_distance = lane_width_m * 0.5 + dist_m * 0.1
            # Move away from the threat: if target is to the right, go left and vice versa.
            direction = "LEFT" if signed > 0 else "RIGHT"

            return {
                "risk_level": 2,
                "avoidance_direction": direction,
                "avoidance_distance_m": round(avoidance_distance, 1),
                "predicted_collision_point": [pred_lat, pred_lng],
                "time_to_collision_ms": time_ahead_ms,
                "trajectory_points": predicted[:5],
            }

    return None


def format_driver_message(avoidance: Optional[dict]) -> str:
    """Format a driver-facing alert message from an avoidance result."""
    if not avoidance:
        return "Path clear. Safe driving."
    direction = avoidance["avoidance_direction"].lower()
    distance = avoidance["avoidance_distance_m"]
    return f"Abnormally fast car approaching! GIVE {distance}m to the {direction}. Take evasive action."
