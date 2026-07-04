"""ForeSight V2V — spatial hashing + the local hazard map.

Two ideas live here:

1. grid_id(): snap a noisy (lat, lng) fix onto a coarse grid cell so that
   independent reports of the *same* pothole -- each with its own GPS jitter --
   collapse onto the *same* key. This is the spatial-hash core algorithm.

2. LocalHazardMap: a plain dict keyed by grid_id -> local hazard object
   (Section 6.4). O(1) upsert/lookup, plus a small linear scan to answer
   "is there a confirmed hazard ahead of me?" (the map is tiny by design).

No network or disk I/O happens here.
"""

from __future__ import annotations

import math
from typing import Any, Iterator, Optional

from protocol import GRID_DECIMALS, STATE_CONFIRMED

EARTH_RADIUS_M = 6_371_000.0


# --- Spatial-hash core -----------------------------------------------------
def grid_id(lat: float, lng: float, decimals: int = GRID_DECIMALS) -> str:
    """Snap a coordinate to its grid cell key.

    Rounding to GRID_DECIMALS (~11 m cells at 4 dp) makes two GPS fixes of the
    same physical spot hash to the same string, which is what lets separate
    vehicles agree they are talking about one pothole.
    """
    return f"{round(lat, decimals)}_{round(lng, decimals)}"


# --- Geometry helpers ------------------------------------------------------
def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two coordinates, in metres."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Initial compass bearing (0-360, 0 = North) from point 1 to point 2."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dlmb = math.radians(lng2 - lng1)
    y = math.sin(dlmb) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlmb)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    """Smallest absolute difference between two compass bearings (0-180)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


class LocalHazardMap:
    """grid_id -> local hazard object. A thin, typed wrapper over a dict."""

    def __init__(self) -> None:
        self._by_grid: dict[str, dict[str, Any]] = {}

    def __contains__(self, gid: str) -> bool:
        return gid in self._by_grid

    def __len__(self) -> int:
        return len(self._by_grid)

    def get(self, gid: str) -> Optional[dict[str, Any]]:
        return self._by_grid.get(gid)

    def put(self, hazard: dict[str, Any]) -> None:
        self._by_grid[hazard["grid_id"]] = hazard

    def remove(self, gid: str) -> None:
        self._by_grid.pop(gid, None)

    def values(self) -> Iterator[dict[str, Any]]:
        return iter(self._by_grid.values())

    def at(self, lat: float, lng: float) -> Optional[dict[str, Any]]:
        """Hazard occupying the caller's own grid cell, if any."""
        return self._by_grid.get(grid_id(lat, lng))

    def nearest_confirmed_ahead(
        self,
        lat: float,
        lng: float,
        heading: float,
        lookahead_m: float,
    ) -> Optional[dict[str, Any]]:
        """Closest CONFIRMED hazard that lies ahead along `heading`.

        "Ahead" = within a forward cone (bearing to the hazard within 90 deg of
        the travel heading) and no farther than `lookahead_m`. Returns the
        hazard object annotated with a `distance_m` key, or None.
        """
        best: Optional[dict[str, Any]] = None
        best_dist = float("inf")
        for hz in self._by_grid.values():
            if hz.get("state") != STATE_CONFIRMED:
                continue
            dist = haversine_m(lat, lng, hz["lat"], hz["lng"])
            if dist > lookahead_m:
                continue
            brg = bearing_deg(lat, lng, hz["lat"], hz["lng"])
            if _angle_diff_deg(brg, heading) > 90.0:
                continue  # behind us or off to the side
            if dist < best_dist:
                best_dist = dist
                best = {**hz, "distance_m": dist}
        return best
