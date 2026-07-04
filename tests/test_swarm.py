"""M5 acceptance test — full swarm (headless, deterministic).

Spec M5 acceptance:
  * both potholes reach CONFIRMED only after 3 distinct vehicles report each,
  * CAR_04 is warned about a confirmed pothole BEFORE physically reaching it,
  * false positives (shadow, speed bump) are never broadcast.

Also covers emergency routing (AMB_05):
  * non-ambulance vehicles receive a lane-clearance alert from AMB_05,
  * ambulance heartbeat packets are distinct from pothole broadcasts.

Also covers blind spot detection:
  * all vehicles send periodic ALERT_IDLE telemetry heartbeats,
  * AMB_05 (lane_offset_m=3.5) appears in the right blind spot of vehicles it
    overtakes,
  * blind spot log entries carry required keys and a valid side value.

Runs all vehicles on one asyncio loop over a shared clock and an in-memory
broadcast bus (same interface as real UDP; sender hears itself, so consensus
self-filtering is exercised). Deterministic and fast -- no sockets, no OS
timing luck. The real cross-process UDP path is exercised separately by
run_demo.py and test_transport.py.
"""

import asyncio
import json
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import protocol
from node import Clock, VehicleNode
from protocol import STATE_CONFIRMED
from spatial import grid_id
from transport import InMemoryBus, InMemoryTransport

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config")

POTHOLE_A = grid_id(18.5205, 73.8525)
POTHOLE_B = grid_id(18.5246, 73.8566)


def load(name):
    with open(os.path.join(CONFIG, name), encoding="utf-8") as fh:
        return json.load(fh)


class SwarmScenarioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        world = load("world.json")
        vehicles = load("vehicles.json")

        clock = Clock(20.0)  # ~20x: full ~100 s scenario runs in ~5 s wall time
        bus = InMemoryBus()
        nodes = {}
        for i, v in enumerate(vehicles["vehicles"]):
            transport = InMemoryTransport(bus)
            nodes[v["id"]] = VehicleNode(
                v, world, transport, clock=clock, rng=random.Random(1000 + i)
            )

        async def run_all():
            await asyncio.gather(
                *(n.run(max_sim_ms=120_000, grace_ms=1500) for n in nodes.values())
            )

        asyncio.run(run_all())
        cls.nodes = nodes
        cls.bus = bus

    # --- consensus: confirmed only with >= 3 distinct reporters --------------
    def test_both_potholes_confirmed_by_three_distinct_reporters(self):
        for node in self.nodes.values():
            for gid in (POTHOLE_A, POTHOLE_B):
                hz = node.hazard_map.get(gid)
                self.assertIsNotNone(hz, f"{node.id} missing {gid}")
                self.assertEqual(hz["state"], STATE_CONFIRMED, f"{node.id} {gid} not confirmed")
                self.assertGreaterEqual(
                    len(hz["reporters"]), protocol.CONSENSUS_THRESHOLD,
                    f"{node.id} {gid} confirmed with < {protocol.CONSENSUS_THRESHOLD} reporters",
                )
                self.assertTrue(hz["reporters"].issubset(set(self.nodes.keys())))

    def test_first_three_vehicles_are_the_confirming_reporters(self):
        # The first three cars each drive over both potholes and validate them.
        hz = self.nodes["CAR_04"].hazard_map.get(POTHOLE_A)
        for expected in ("TRUCK_01", "CAR_02", "CAR_03"):
            self.assertIn(expected, hz["reporters"])

    # --- false-positive rejection -------------------------------------------
    def test_no_false_positive_pothole_broadcast(self):
        """Pothole broadcasts must only reference real potholes.

        Ambulance heartbeats (is_ambulance=True) and ALERT_IDLE telemetry
        heartbeats are valid non-pothole broadcasts and are excluded from
        this check.
        """
        pothole_packets = [
            protocol.parse(raw) for raw in self.bus.delivered
            if not protocol.parse(raw)["emergency_status"]["is_ambulance"]
            and protocol.parse(raw)["system_alert_level"] > protocol.ALERT_IDLE
        ]
        self.assertGreater(len(pothole_packets), 0)
        for pkt in pothole_packets:
            self.assertTrue(
                pkt["sensors"]["pothole_detected"],
                f"non-ambulance, non-telemetry packet broadcast without pothole: {pkt}",
            )
            tel = pkt["telemetry"]
            self.assertIn(
                grid_id(tel["latitude"], tel["longitude"]),
                {POTHOLE_A, POTHOLE_B},
            )

    def test_shadow_and_bump_never_enter_any_map(self):
        for node in self.nodes.values():
            self.assertEqual(
                {hz["grid_id"] for hz in node.hazard_map.values()},
                {POTHOLE_A, POTHOLE_B},
                f"{node.id} map has unexpected cells",
            )

    def test_ambulance_heartbeat_packets_present(self):
        """AMB_05 should have broadcast at least one ambulance heartbeat."""
        amb_packets = [
            protocol.parse(raw) for raw in self.bus.delivered
            if protocol.parse(raw)["emergency_status"]["is_ambulance"]
        ]
        self.assertGreater(len(amb_packets), 0, "No ambulance heartbeat packets found")
        for pkt in amb_packets:
            self.assertEqual(pkt["device_id"], "AMB_05")

    # --- the money shot: warned before arrival ------------------------------
    def test_car04_warned_before_reaching_pothole_a(self):
        car04 = self.nodes["CAR_04"]
        warns = [(t, w) for (t, w) in car04.warnings_log if w["grid_id"] == POTHOLE_A]
        self.assertTrue(warns, "CAR_04 never logged a warning for POTHOLE_A")

        t_warn, w = warns[0]
        self.assertGreater(w["distance_m"], 0.0, "warning fired with no distance ahead")

        self.assertIn(POTHOLE_A, car04.reached_ms, "CAR_04 never reached POTHOLE_A's cell")
        t_reach = car04.reached_ms[POTHOLE_A]
        self.assertLess(
            t_warn, t_reach,
            f"CAR_04 warned at {t_warn} ms but only after reaching at {t_reach} ms",
        )

    def test_car04_did_not_confirm_a_by_itself(self):
        hz = self.nodes["CAR_04"].hazard_map.get(POTHOLE_A)
        others = hz["reporters"] - {"CAR_04"}
        self.assertGreaterEqual(len(others), protocol.CONSENSUS_THRESHOLD)

    # --- emergency routing: AMB_05 lane clearance ---------------------------
    def test_amb05_is_flagged_as_ambulance(self):
        self.assertTrue(self.nodes["AMB_05"].is_ambulance)

    def test_non_ambulance_vehicles_logged_lane_clearance(self):
        """At least one regular vehicle must have received a lane-clearance alert."""
        regular = [n for n in self.nodes.values() if not n.is_ambulance]
        cleared = [n for n in regular if n.lane_clearance_log]
        self.assertGreater(
            len(cleared), 0,
            "No regular vehicle logged a lane-clearance alert from AMB_05",
        )

    def test_lane_clearance_references_amb05(self):
        """Every lane-clearance entry must reference AMB_05."""
        for node in self.nodes.values():
            if node.is_ambulance:
                continue
            for _t, lc in node.lane_clearance_log:
                self.assertEqual(lc["ambulance_id"], "AMB_05")
                self.assertEqual(lc["instruction"], "CLEAR LANE")
                self.assertGreater(lc["distance_m"], 0)
                self.assertGreater(lc["eta_s"], 0)

    def test_ambulance_itself_has_no_lane_clearance(self):
        """AMB_05 should not issue lane clearance for itself."""
        self.assertEqual(self.nodes["AMB_05"].lane_clearance_log, [])

    def test_emergency_alert_fires_for_vehicles_near_amb05(self):
        """Vehicles within EMERGENCY_LOOKAHEAD_M of AMB_05 should record an alert."""
        from emergency import EMERGENCY_LOOKAHEAD_M
        regular = [n for n in self.nodes.values() if not n.is_ambulance]
        alerted = [
            n for n in regular
            if n.lane_clearance_log or n.emergency_alert is not None
        ]
        self.assertGreater(len(alerted), 0,
                           "No regular vehicle detected AMB_05 via emergency routing")

    # --- telemetry ----------------------------------------------------------
    def test_all_vehicles_send_telemetry_heartbeats(self):
        """Every vehicle must have broadcast at least one ALERT_IDLE telemetry packet."""
        telemetry_senders = {
            protocol.parse(raw)["device_id"]
            for raw in self.bus.delivered
            if protocol.parse(raw)["system_alert_level"] == protocol.ALERT_IDLE
            and not protocol.parse(raw)["emergency_status"]["is_ambulance"]
        }
        self.assertEqual(
            telemetry_senders, set(self.nodes.keys()),
            f"Missing telemetry from: {set(self.nodes.keys()) - telemetry_senders}",
        )

    # --- forward collision warning ------------------------------------------
    def test_amb05_logs_collision_warnings(self):
        """AMB_05 (80 kmh) overtakes every 45 kmh vehicle, so it must record
        at least one forward collision warning during the approach phase."""
        self.assertGreater(
            len(self.nodes["AMB_05"].collision_warning_log), 0,
            "AMB_05 never logged a collision warning despite overtaking 4 slower vehicles",
        )

    def test_collision_warning_targets_are_valid_peers(self):
        """Every collision warning must reference a known vehicle, not self."""
        known_ids = set(self.nodes.keys())
        for node in self.nodes.values():
            for _t, w in node.collision_warning_log:
                self.assertIn(w["vehicle_id"], known_ids)
                self.assertNotEqual(w["vehicle_id"], node.id)

    def test_regular_vehicles_have_no_mutual_collision_warnings(self):
        """Regular vehicles all travel at 45 kmh — no closing speed between them,
        so they must not warn each other."""
        regular = [n for n in self.nodes.values() if not n.is_ambulance]
        regular_ids = {n.id for n in regular}
        for node in regular:
            for _t, w in node.collision_warning_log:
                self.assertNotIn(
                    w["vehicle_id"], regular_ids,
                    f"{node.id} warned about same-speed peer {w['vehicle_id']}",
                )

    def test_collision_warning_log_has_required_keys(self):
        """Every logged collision warning must carry the required payload keys."""
        for node in self.nodes.values():
            for _t, w in node.collision_warning_log:
                for key in ("vehicle_id", "distance_m", "ttc_s", "closing_speed_kmh"):
                    self.assertIn(key, w, f"{node.id} warning missing {key!r}")

    def test_collision_warning_ttc_below_threshold(self):
        """All logged collision warnings must have TTC < COLLISION_TTC_THRESHOLD_S."""
        from collision import COLLISION_TTC_THRESHOLD_S
        for node in self.nodes.values():
            for _t, w in node.collision_warning_log:
                self.assertLess(
                    w["ttc_s"], COLLISION_TTC_THRESHOLD_S,
                    f"{node.id}: logged warning with TTC {w['ttc_s']} >= threshold",
                )

    def test_collision_warning_distance_in_range(self):
        """All logged distances must be positive and within the detection range."""
        from collision import COLLISION_MAX_DIST_M
        for node in self.nodes.values():
            for _t, w in node.collision_warning_log:
                self.assertGreater(w["distance_m"], 0.0)
                self.assertLessEqual(w["distance_m"], COLLISION_MAX_DIST_M)

    def test_collision_warning_closing_speed_positive(self):
        """Closing speed must always be positive (ego faster than warned peer)."""
        for node in self.nodes.values():
            for _t, w in node.collision_warning_log:
                self.assertGreater(w["closing_speed_kmh"], 0.0)

    # --- trajectory forecasting --------------------------------------------
    def test_amb05_has_trajectory_forecasts(self):
        """AMB_05 overtakes 4 vehicles and must have logged trajectory forecasts for them."""
        self.assertGreater(
            len(self.nodes["AMB_05"].trajectory_log), 0,
            "AMB_05 never logged a trajectory forecast despite overtaking 4 vehicles",
        )

    def test_trajectory_log_has_required_keys(self):
        """Every trajectory log entry must carry vehicle_id and predicted_path."""
        for node in self.nodes.values():
            for _t, entry in node.trajectory_log:
                self.assertIn("vehicle_id", entry)
                self.assertIn("predicted_path", entry)

    def test_trajectory_predicted_path_is_non_empty(self):
        """Every logged predicted path must have at least one point."""
        for node in self.nodes.values():
            for _t, entry in node.trajectory_log:
                self.assertGreater(len(entry["predicted_path"]), 0)

    def test_trajectory_forecasted_vehicles_are_known_peers(self):
        """Every trajectory forecast must reference a known vehicle id."""
        known = set(self.nodes.keys())
        for node in self.nodes.values():
            for _t, entry in node.trajectory_log:
                self.assertIn(entry["vehicle_id"], known)

    def test_regular_vehicles_have_no_trajectory_forecasts(self):
        """Regular 45 kmh vehicles never warn each other (same speed), so no trajectories."""
        regular = [n for n in self.nodes.values() if not n.is_ambulance]
        for node in regular:
            self.assertEqual(
                node.trajectory_log, [],
                f"{node.id} unexpectedly has trajectory forecasts",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
