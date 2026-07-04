"""M2 tests — HazardMap tracking/expiration and compute_braking_alert geometry.

Mirrors the structure of tests/test_emergency.py: mock telemetry built by
hand (no network I/O anywhere in braking_alert.py, so no mocking of sockets
is needed -- only of the wall-clock, via HazardMap's injectable `now_ms`).
"""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from braking_alert import (
    BRAKING_LOOKAHEAD_M,
    HazardMap,
    compute_braking_alert,
)
from spatial import haversine_m


def real_now_ms() -> int:
    """
    Actual wall-clock time in ms, taken fresh at call time.

    IMPORTANT: HazardMap.active_hazards() always sweeps using the REAL
    clock internally (its own now_ms defaults to None -> real time), even
    when a token was inserted with an explicit, arbitrary `now_ms`. Any
    test that inserts a token with a small/arbitrary timestamp (e.g. 1000)
    and then reads back through active_hazards() -- or through
    compute_braking_alert(), which calls active_hazards() -- will see that
    token as decades stale and silently pruned. Tests that aren't
    specifically exercising expiration should anchor their timestamps to
    real_now_ms() (or just omit now_ms entirely) so the implicit,
    real-clock sweep doesn't interfere with what's actually being tested.
    """
    return int(time.time() * 1000)

# ---------------------------------------------------------------------------
# Shared mock telemetry. Host vehicle sits at the origin, facing due north
# (heading 0). Offsets below are expressed in whole degrees of latitude so
# the geometry is easy to reason about by eye; ~0.0009 deg of latitude is
# roughly 100 m, which is what we use for "clearly inside lookahead".
# ---------------------------------------------------------------------------
HOST_LAT = 0.0
HOST_LNG = 0.0
HOST_HEADING_NORTH = 0.0

# ~100 m north of the host -- comfortably inside BRAKING_LOOKAHEAD_M (150 m).
NEAR_LAT_OFFSET = 0.0009
# ~300 m north of the host -- outside BRAKING_LOOKAHEAD_M.
FAR_LAT_OFFSET = 0.0027


def mock_hazard_token(
    hazard_map: HazardMap,
    vehicle_id: str,
    lat: float,
    lng: float,
    heading: float,
    speed_kmh: float = 40.0,
    alert_level: int = 2,
    hard_braking_detected: bool = True,
    now_ms: int = None,
) -> None:
    """Helper: push a mock ESP-NOW-derived hazard token into a HazardMap.

    Defaults (alert_level=2, hard_braking_detected=True) represent a
    genuine "slammed on the brakes" broadcast, since that's the only kind
    of token this module's logic is built to react to.

    `now_ms` defaults to None, meaning "use the real wall clock" (same as
    HazardMap.update()'s own default) -- see real_now_ms()'s docstring for
    why that matters whenever active_hazards()/compute_braking_alert() will
    be called afterwards.
    """
    hazard_map.update(
        vehicle_id=vehicle_id,
        lat=lat,
        lng=lng,
        heading=heading,
        speed_kmh=speed_kmh,
        system_alert_level=alert_level,
        hard_braking_detected=hard_braking_detected,
        now_ms=now_ms,
    )


class HazardMapDataTest(unittest.TestCase):
    """Data collection / updating behavior of HazardMap, independent of geometry."""

    def test_update_stores_a_qualifying_hazard(self):
        hm = HazardMap()
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0)
        self.assertEqual(len(hm), 1)
        (token,) = hm.active_hazards()
        self.assertEqual(token["vehicle_id"], "CAR_A")
        self.assertTrue(token["hard_braking_detected"])

    def test_update_ignores_low_alert_level(self):
        # alert_level < 2 means "not actually a hard-braking event" per the
        # ESP32 firmware contract -- must be dropped, not stored.
        hm = HazardMap()
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0, alert_level=1)
        self.assertEqual(len(hm), 0)

    def test_update_ignores_missing_braking_flag(self):
        hm = HazardMap()
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0, hard_braking_detected=False)
        self.assertEqual(len(hm), 0)

    def test_update_refreshes_existing_vehicle_rather_than_duplicating(self):
        hm = HazardMap()
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0)
        before_second_update = real_now_ms()
        mock_hazard_token(hm, "CAR_A", 1.5, 2.5, 95.0)
        # Same vehicle_id -> one entry, refreshed in place (not two tokens).
        self.assertEqual(len(hm), 1)
        (token,) = hm.active_hazards()
        self.assertEqual(token["lat"], 1.5)
        self.assertEqual(token["lng"], 2.5)
        self.assertEqual(token["heading"], 95.0)
        # ts_ms was refreshed to (at least) the time of the second update.
        self.assertGreaterEqual(token["ts_ms"], before_second_update)

    def test_tracks_multiple_distinct_vehicles(self):
        hm = HazardMap()
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0)
        mock_hazard_token(hm, "CAR_B", 3.0, 4.0, 180.0)
        self.assertEqual(len(hm), 2)


class HazardMapExpirationTest(unittest.TestCase):
    """HazardMap's self-healing expiration routine: sweep_expired()."""

    def test_fresh_hazard_survives_a_sweep(self):
        hm = HazardMap(ttl_ms=5_000)
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0, now_ms=10_000)
        hm.sweep_expired(now_ms=12_000)  # only 2s elapsed, well under TTL
        self.assertEqual(len(hm), 1)

    def test_stale_hazard_is_removed_on_sweep(self):
        hm = HazardMap(ttl_ms=5_000)
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0, now_ms=10_000)
        hm.sweep_expired(now_ms=20_000)  # 10s elapsed, past the 5s TTL
        self.assertEqual(len(hm), 0)

    def test_expiration_is_per_vehicle(self):
        # Anchor to the real clock: OLD_CAR is stamped well outside the TTL,
        # FRESH_CAR well inside it. active_hazards() below performs its own
        # implicit sweep against the (slightly later) real wall clock, which
        # is harmless here since both offsets are anchored to "now" with
        # wide margins -- unlike arbitrary small timestamps, which the
        # implicit real-clock sweep would treat as decades stale.
        now = real_now_ms()
        hm = HazardMap(ttl_ms=5_000)
        mock_hazard_token(hm, "OLD_CAR", 1.0, 2.0, 90.0, now_ms=now - 20_000)
        mock_hazard_token(hm, "FRESH_CAR", 3.0, 4.0, 90.0, now_ms=now - 500)

        hm.sweep_expired(now_ms=now)  # explicit sweep, tested directly

        remaining_ids = {token["vehicle_id"] for token in hm.active_hazards()}
        self.assertEqual(remaining_ids, {"FRESH_CAR"})

    def test_active_hazards_sweeps_automatically(self):
        # Callers shouldn't have to remember to call sweep_expired()
        # themselves before reading -- active_hazards() does it for them.
        hm = HazardMap(ttl_ms=1_000)
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0, now_ms=0)
        # No explicit sweep_expired() call here.
        tokens = hm.active_hazards()  # implicit sweep at now = current wall time
        # Wall-clock "now" is far past ts_ms=0 plus a 1s TTL, so it's gone.
        self.assertEqual(tokens, [])

    def test_prune_alias_still_works(self):
        # Backward-compat alias for older call sites.
        hm = HazardMap(ttl_ms=5_000)
        mock_hazard_token(hm, "CAR_A", 1.0, 2.0, 90.0, now_ms=0)
        hm.prune(now_ms=10_000)
        self.assertEqual(len(hm), 0)


class ComputeBrakingAlertGeometryTest(unittest.TestCase):
    """The three geometric gates inside compute_braking_alert()."""

    # 1. TRUE POSITIVE ----------------------------------------------------
    def test_true_positive_alert_fires(self):
        hm = HazardMap()
        mock_hazard_token(
            hm,
            "CAR_AHEAD",
            lat=HOST_LAT + NEAR_LAT_OFFSET,
            lng=HOST_LNG,
            heading=HOST_HEADING_NORTH,  # same direction as host
        )

        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)

        self.assertIsNotNone(alert)
        self.assertEqual(alert["type"], "SUDDEN_BRAKING")
        self.assertEqual(alert["vehicle_id"], "CAR_AHEAD")
        # Sanity-check the reported distance is actually within lookahead
        # and roughly matches what haversine_m independently computes.
        expected_distance = haversine_m(
            HOST_LAT, HOST_LNG, HOST_LAT + NEAR_LAT_OFFSET, HOST_LNG
        )
        self.assertAlmostEqual(alert["distance_m"], expected_distance, delta=1.0)
        self.assertLessEqual(alert["distance_m"], BRAKING_LOOKAHEAD_M)

    def test_true_positive_picks_nearest_when_multiple_qualify(self):
        hm = HazardMap()
        mock_hazard_token(
            hm, "CAR_NEAR", lat=HOST_LAT + NEAR_LAT_OFFSET / 2, lng=HOST_LNG,
            heading=HOST_HEADING_NORTH,
        )
        mock_hazard_token(
            hm, "CAR_FARTHER_BUT_STILL_IN_RANGE", lat=HOST_LAT + NEAR_LAT_OFFSET,
            lng=HOST_LNG, heading=HOST_HEADING_NORTH,
        )

        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)

        self.assertIsNotNone(alert)
        self.assertEqual(alert["vehicle_id"], "CAR_NEAR")

    # 2. FALSE POSITIVE ISOLATION -- DISTANCE ------------------------------
    def test_no_alert_when_hazard_beyond_lookahead(self):
        hm = HazardMap()
        mock_hazard_token(
            hm,
            "CAR_TOO_FAR",
            lat=HOST_LAT + FAR_LAT_OFFSET,
            lng=HOST_LNG,
            heading=HOST_HEADING_NORTH,  # same direction, correctly "ahead"
        )

        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)

        self.assertIsNone(alert)

    # 3. FALSE POSITIVE ISOLATION -- DIRECTION -----------------------------
    def test_no_alert_when_hazard_is_behind_host(self):
        hm = HazardMap()
        # South of the host (behind us, since we face north), same heading.
        mock_hazard_token(
            hm,
            "CAR_BEHIND",
            lat=HOST_LAT - NEAR_LAT_OFFSET,
            lng=HOST_LNG,
            heading=HOST_HEADING_NORTH,
        )

        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)

        self.assertIsNone(alert)

    def test_no_alert_when_hazard_heading_is_orthogonal(self):
        # Positioned ahead (within range and in the forward cone), but the
        # hazard vehicle itself is heading east (90 deg) while we head
        # north (0 deg) -- a 90 deg heading difference is outside
        # SAME_HEADING_TOL_DEG, so this must not fire.
        hm = HazardMap()
        mock_hazard_token(
            hm,
            "CAR_CROSSING",
            lat=HOST_LAT + NEAR_LAT_OFFSET,
            lng=HOST_LNG,
            heading=90.0,
        )

        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)

        self.assertIsNone(alert)

    def test_no_alert_when_hazard_heading_is_oncoming(self):
        # Directly ahead, but heading 180 deg -- oncoming traffic, not our
        # lane group.
        hm = HazardMap()
        mock_hazard_token(
            hm,
            "CAR_ONCOMING",
            lat=HOST_LAT + NEAR_LAT_OFFSET,
            lng=HOST_LNG,
            heading=180.0,
        )

        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)

        self.assertIsNone(alert)

    def test_no_alert_on_empty_hazard_map(self):
        hm = HazardMap()
        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)
        self.assertIsNone(alert)

    def test_no_alert_once_hazard_has_expired(self):
        # Geometrically perfect (near, ahead, same heading) but stale --
        # expiration must take priority over geometry, since
        # active_hazards() sweeps before compute_braking_alert() ever sees it.
        hm = HazardMap(ttl_ms=1_000)
        mock_hazard_token(
            hm,
            "CAR_STALE",
            lat=HOST_LAT + NEAR_LAT_OFFSET,
            lng=HOST_LNG,
            heading=HOST_HEADING_NORTH,
            now_ms=0,
        )
        hm.sweep_expired(now_ms=5_000)  # well past the 1s TTL

        alert = compute_braking_alert(hm, HOST_LAT, HOST_LNG, HOST_HEADING_NORTH)

        self.assertIsNone(alert)


if __name__ == "__main__":
    unittest.main(verbosity=2)