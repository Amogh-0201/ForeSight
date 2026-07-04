"""ForeSight V2V — driver look-ahead warning.

The payoff of the whole system: decide whether a CONFIRMED hazard lies on the
road ahead, close enough to warn the driver *before* they reach it. All the
geometry lives in `spatial.nearest_confirmed_ahead`; this module just turns its
answer into the small warning dict the dashboard renders.
"""

from __future__ import annotations

from typing import Optional

from protocol import WARN_LOOKAHEAD_M


def compute_warning(
    hazard_map,
    lat: float,
    lng: float,
    heading: float,
    lookahead_m: float = WARN_LOOKAHEAD_M,
) -> Optional[dict]:
    """Return a warning dict for the nearest confirmed hazard ahead, else None.

    Shape: {"distance_m": <float>, "hazard_type": <str>, "grid_id": <str>}.
    """
    hz = hazard_map.nearest_confirmed_ahead(lat, lng, heading, lookahead_m)
    if hz is None:
        return None
    return {
        "distance_m": round(hz["distance_m"], 1),
        "hazard_type": hz["hazard_type"],
        "grid_id": hz["grid_id"],
    }
