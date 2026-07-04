"""ForeSight V2V — distributed consensus over road hazards.

Consensus core: a hazard is real only when CONSENSUS_THRESHOLD *distinct*
vehicles have independently validated the same grid cell. Each hazard object
carries a set of reporter ids; adding a reporter is idempotent (a vehicle
shouting twice cannot manufacture agreement). When the set reaches the
threshold the hazard flips PENDING -> CONFIRMED.

Design choice: this module performs NO network I/O. A *local* validation
returns the unified V2V packet that the node layer is responsible for
broadcasting; a *received* packet updates state only. That keeps the consensus
logic pure and unit-testable, and keeps the "broadcast only what I saw myself"
rule impossible to violate by accident.

The wire packet is per-vehicle telemetry, not a per-hazard event: a pothole
report is a packet whose ``sensors.pothole_detected`` is set, anchored at the
sender's ``telemetry`` position. So the receiver derives the grid cell from
that position and takes the sender's ``device_id`` as the reporter; ``severity``
comes from ``impact_gz``. Packets that are not pothole reports are ignored here
(Features 2-3 consume the emergency/proxy blocks elsewhere).
"""

from __future__ import annotations

from typing import Any, Optional

from protocol import (
    ALERT_ATTENTION,
    CONSENSUS_THRESHOLD,
    HAZARD_POTHOLE,
    HAZARD_TTL_MS,
    STATE_CONFIRMED,
    STATE_PENDING,
    make_v2v_packet,
    severity_from_gz,
)
from spatial import grid_id


class ConsensusEngine:
    def __init__(
        self,
        hazard_map,
        self_id: str,
        threshold: int = CONSENSUS_THRESHOLD,
        ttl_ms: int = HAZARD_TTL_MS,
    ) -> None:
        self.map = hazard_map
        self.self_id = self_id
        self.threshold = threshold
        self.ttl_ms = ttl_ms

    # -- public API ---------------------------------------------------------
    def on_local_validation(
        self,
        lat: float,
        lng: float,
        impact_gz: float,
        speed_kmh: float,
        heading_deg: float,
        now_ms: int,
    ) -> dict[str, Any]:
        """Record a pothole *this* vehicle validated, and return the unified V2V
        packet to broadcast. The reporter is always `self_id`.

        The packet reports the pothole at this vehicle's `telemetry` position
        (the fused hazard coordinate), at ALERT_ATTENTION with
        `sensors.pothole_detected` set — exactly what a receiver folds back in.
        """
        gid = grid_id(lat, lng)
        self._apply_report(
            gid, lat, lng, HAZARD_POTHOLE, severity_from_gz(impact_gz), self.self_id, now_ms
        )
        return make_v2v_packet(
            device_id=self.self_id,
            timestamp=now_ms,
            lat=lat,
            lng=lng,
            speed_kmh=speed_kmh,
            heading_deg=heading_deg,
            alert_level=ALERT_ATTENTION,
            pothole_detected=True,
            impact_gz=impact_gz,
        )

    def on_received(self, packet: dict[str, Any], now_ms: int) -> None:
        """Fold a unified V2V packet heard from another vehicle into local state.

        Only pothole reports affect the hazard map; other packets are ignored
        here. Never re-broadcasts. Ignores our own reports echoed back to us.
        """
        if packet.get("device_id") == self.self_id:
            return
        if not packet["sensors"]["pothole_detected"]:
            return
        tel = packet["telemetry"]
        lat, lng = tel["latitude"], tel["longitude"]
        self._apply_report(
            grid_id(lat, lng),
            lat,
            lng,
            HAZARD_POTHOLE,
            severity_from_gz(packet["sensors"]["impact_gz"]),
            packet["device_id"],
            now_ms,
        )

    def sweep_expired(self, now_ms: int) -> list[str]:
        """Drop hazards with no fresh report within ttl_ms (self-healing).

        Returns the grid_ids removed (handy for logging/tests).
        """
        stale = [
            hz["grid_id"]
            for hz in self.map.values()
            if now_ms - hz["last_seen_ms"] > self.ttl_ms
        ]
        for gid in stale:
            self.map.remove(gid)
        return stale

    # -- internals ----------------------------------------------------------
    def _apply_report(
        self,
        grid_id: str,
        lat: float,
        lng: float,
        hazard_type: str,
        severity: int,
        reporter_id: str,
        now_ms: int,
    ) -> dict[str, Any]:
        hz = self.map.get(grid_id)
        if hz is None:
            hz = {
                "grid_id": grid_id,
                "lat": lat,
                "lng": lng,
                "hazard_type": hazard_type,
                "severity": int(severity),
                "reporters": set(),          # a set => duplicates can't inflate the count
                "first_seen_ms": now_ms,
                "last_seen_ms": now_ms,
                "state": STATE_PENDING,
            }
            self.map.put(hz)

        hz["reporters"].add(reporter_id)
        hz["last_seen_ms"] = now_ms
        hz["severity"] = max(hz["severity"], int(severity))

        # Threshold crossing is the only path to CONFIRMED; it never reverts.
        if len(hz["reporters"]) >= self.threshold:
            hz["state"] = STATE_CONFIRMED

        return hz
