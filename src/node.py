"""ForeSight V2V — the vehicle node runtime.

A `VehicleNode` is one autonomous car: it drives, senses, fuses, reaches
consensus with its peers, and warns its driver -- all on a single asyncio loop,
with no coordinator anywhere. This file wires the pure-logic modules
(fusion / spatial / consensus) to the outside world (sensors + transport) and
runs the concurrent tasks described in Section 8 of the spec:

    motion  -> advances position along the road
    sensor  -> Camera/IMU events -> fusion -> local validation -> broadcast
    receive -> UDP datagrams -> consensus.on_received
    aging   -> TTL sweep (self-healing) + fusion window expiry
    status  -> confirmations + driver warning (and, later, dashboard push)

`Clock` lets the whole simulation run at a wall-clock multiple (`time_factor`)
without distorting any *relative* timing: sim timestamps and every interval
(fusion window, wheel delay, start offsets) stay identical; only real sleeps
are divided by the factor. factor=1.0 is real time for the live demo.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import sys
import time
from collections import deque
from typing import Optional

import alert_throttling as at
from alert_throttling import AlertThrottler
import protocol
import voice_guidance as vg
from blindspot import PeerMap, lateral_offset
from speed_alert import compute_high_speed_vehicles
from braking_alert import HazardMap as BrakingHazardMap, compute_braking_alert
from collision import compute_collision_warnings
from trajectory_prediction import predict_trajectory
from consensus import ConsensusEngine
from emergency import EmergencyMap, compute_emergency_alert, compute_lane_clearance
from fusion import FusionEngine
from sensors import CameraEvent, ImuEvent, SimulatedSensorSource
from spatial import LocalHazardMap, bearing_deg, grid_id, haversine_m
from voice_guidance import VoiceGuidance
from warning import compute_warning


_HIRES_TIMER_ENABLED = False


def _enable_high_resolution_timer() -> None:
    """Ask Windows for ~1 ms timer granularity (default is ~15 ms).

    Without this, asyncio.sleep floors at ~15 ms, which -- multiplied by a fast
    time_factor -- would balloon past the 250 ms fusion window and break the
    camera/jolt correlation. No-op off Windows and safe to call repeatedly.
    """
    global _HIRES_TIMER_ENABLED
    if _HIRES_TIMER_ENABLED or sys.platform != "win32":
        return
    try:
        ctypes.WinDLL("winmm").timeBeginPeriod(1)
        _HIRES_TIMER_ENABLED = True
    except Exception:  # pragma: no cover - best effort
        pass


class Clock:
    """Monotonic simulation clock, optionally faster than wall time."""

    def __init__(self, time_factor: float = 1.0) -> None:
        self.factor = float(time_factor)
        self._t0 = time.monotonic()
        _enable_high_resolution_timer()

    def now_ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000.0 * self.factor)

    async def sleep_ms(self, sim_ms: float) -> None:
        await asyncio.sleep(max(0.0, (sim_ms / 1000.0) / self.factor))


class Motion:
    """Advances a vehicle along a road polyline at a constant speed.

    Position is a pure function of the clock (no accumulated drift): given the
    time, we know exactly how far along the road the vehicle is. It sits at the
    start until `start_offset_s` has elapsed, which is how the demo staggers the
    four cars so they meet each feature one after another.
    """

    def __init__(self, road: list, speed_kmh: float, clock: Clock, start_offset_s: float = 0.0) -> None:
        self.pts = [(float(a), float(b)) for a, b in road]
        self.clock = clock
        self.speed_ms = speed_kmh * 1000.0 / 3600.0
        self.offset_ms = start_offset_s * 1000.0
        self.seglens = [
            haversine_m(*self.pts[i], *self.pts[i + 1]) for i in range(len(self.pts) - 1)
        ]
        self.total = sum(self.seglens) or 1.0

    def _distance_at(self, now_ms: int) -> float:
        moving_s = max(0.0, now_ms - self.offset_ms) / 1000.0
        return min(self.total, self.speed_ms * moving_s)

    def state_at(self, now_ms: int) -> tuple[float, float, float]:
        """Return (lat, lng, heading_deg) at sim time now_ms."""
        d = self._distance_at(now_ms)
        acc = 0.0
        for i, seg in enumerate(self.seglens):
            if d <= acc + seg or i == len(self.seglens) - 1:
                frac = 0.0 if seg == 0 else min(max((d - acc) / seg, 0.0), 1.0)
                (la0, lo0), (la1, lo1) = self.pts[i], self.pts[i + 1]
                lat = la0 + frac * (la1 - la0)
                lng = lo0 + frac * (lo1 - lo0)
                return lat, lng, bearing_deg(la0, lo0, la1, lo1)
            acc += seg
        la, lo = self.pts[-1]
        return la, lo, 0.0

    def state(self) -> tuple[float, float, float]:
        return self.state_at(self.clock.now_ms())

    def position(self) -> tuple[float, float]:
        lat, lng, _ = self.state()
        return lat, lng

    def finished_at(self, now_ms: int) -> bool:
        return self._distance_at(now_ms) >= self.total

    def finished(self) -> bool:
        return self.finished_at(self.clock.now_ms())


class VehicleNode:
    def __init__(
        self,
        vehicle: dict,
        world: dict,
        transport,
        *,
        clock: Optional[Clock] = None,
        time_factor: float = 1.0,
        rng=None,
        logger: Optional[logging.Logger] = None,
        enable_voice: bool = False,
    ) -> None:
        self.id = vehicle["id"]
        self.vehicle_type = vehicle.get("type", "")
        self.speed_kmh = float(vehicle["speed_kmh"])
        self.clock = clock or Clock(time_factor)
        self.transport = transport
        self.world = world

        # Pure-logic core (unchanged whether sim or real hardware feeds it).
        self.hazard_map = LocalHazardMap()
        self.consensus = ConsensusEngine(self.hazard_map, self.id)
        self.fusion = FusionEngine()

        # Simulation-facing pieces.
        self.motion = Motion(
            world["road"], vehicle["speed_kmh"], self.clock, vehicle.get("start_offset_s", 0)
        )
        self.sensors = SimulatedSensorSource(
            world["features"], self.motion.position, self.clock, rng=rng
        )

        self.is_ambulance = bool(vehicle.get("is_ambulance", False))
        # Positive = right of heading (used by overtaking / passing-lane vehicles).
        self.lane_offset_m = float(vehicle.get("lane_offset_m", 0.0))
        self.log = logger or logging.getLogger(f"veh.{self.id}")
        self.transport.on_datagram = self._on_datagram

        # Observable state (used by dashboards and by acceptance tests).
        self.broadcast_count = 0
        self.broadcasts: list[dict] = []
        self.warning: Optional[dict] = None
        self.warnings_log: list[tuple[int, dict]] = []
        self.confirmations_log: list[tuple[int, str]] = []
        self.reached_ms: dict[str, int] = {}   # grid_id -> when we drove into its cell
        self.packet_log: deque = deque(maxlen=20)  # recent TX/RX for the dashboard panel
        self._confirmed_seen: set[str] = set()
        self._running = False

        # Emergency routing state.
        self.emergency_map = EmergencyMap()
        self.emergency_alert: Optional[dict] = None
        self.lane_clearance: Optional[dict] = None
        self.lane_clearance_log: list[tuple[int, dict]] = []

        # Peer tracking (used by collision, trajectory, and high-speed detection).
        self.peer_map = PeerMap()

        # High-speed vehicle detection state.
        self.high_speed_vehicles: list[dict] = []
        self.high_speed_log: list[tuple[int, dict]] = []
        self._high_speed_set: set[str] = set()

        # Forward collision warning state.
        self.collision_warnings: list[dict] = []
        self.collision_warning_log: list[tuple[int, dict]] = []
        self._collision_warned_set: set[str] = set()

        # Trajectory forecasting: predicted paths for collision-warned vehicles.
        self.trajectory_forecasts: dict[str, list] = {}
        self.trajectory_log: list[tuple[int, dict]] = []
        self._trajectory_tracked_set: set[str] = set()

        # Hard braking alert state.
        self.braking_map = BrakingHazardMap()
        self.braking_alert: Optional[dict] = None
        self.braking_log: list[tuple[int, dict]] = []

        # Voice guidance: optional TTS layer that vocalizes driver alerts.
        self.voice: Optional[VoiceGuidance] = VoiceGuidance() if enable_voice else None

        # Alert throttling: priority-queue-based UI-layer filter that surfaces
        # only the most critical threat and suppresses lower-priority alerts
        # during emergencies.
        self.throttler = AlertThrottler()
        self.throttled_alert: Optional[dict] = None

    # -- receive path -------------------------------------------------------
    def _on_datagram(self, data: bytes, addr) -> None:
        try:
            pkt = protocol.parse(data)
        except protocol.ProtocolError:
            return  # a corrupt/foreign datagram must never disturb a node
        now = self.clock.now_ms()
        sender = pkt["device_id"]
        if sender != self.id:  # don't log our own echoed broadcasts
            self._log_packet("RX", pkt, now)
        self.consensus.on_received(pkt, now)

        if sender != self.id:
            tel = pkt["telemetry"]
            # Update peer map for blind spot detection (all non-self V2V vehicles).
            self.peer_map.update(
                sender,
                tel["latitude"], tel["longitude"],
                tel["speed_kmh"], tel["heading_deg"],
                now,
            )
            # Emergency routing: additionally track ambulance position separately.
            if pkt["emergency_status"]["is_ambulance"]:
                self.emergency_map.update(
                    sender,
                    tel["latitude"], tel["longitude"],
                    tel["speed_kmh"], tel["heading_deg"],
                    now,
                )
            # Hard braking: feed any hard-braking broadcast into the local map.
            if pkt["sensors"]["hard_braking_detected"]:
                self.braking_map.update(
                    vehicle_id=sender,
                    lat=tel["latitude"],
                    lng=tel["longitude"],
                    heading=tel["heading_deg"],
                    speed_kmh=tel["speed_kmh"],
                    system_alert_level=pkt["system_alert_level"],
                    hard_braking_detected=True,
                    now_ms=now,
                )

    def _log_packet(self, direction: str, pkt: dict, now_ms: int) -> None:
        # Keep the dashboard's packet-feed keys stable (reporter_id/hazard_type/
        # grid_id) by deriving them from the unified packet, so the browser UI is
        # untouched by the wire-format change.
        tel = pkt["telemetry"]
        self.packet_log.append({
            "dir": direction,
            "reporter_id": pkt["device_id"],
            "hazard_type": protocol.packet_hazard_label(pkt),
            "grid_id": grid_id(tel["latitude"], tel["longitude"]),
            "alert_level": pkt["system_alert_level"],
            "ts": now_ms,
        })

    def _offset_position(self, lat: float, lng: float, heading: float) -> tuple[float, float]:
        """Apply this vehicle's lane_offset_m to a broadcast position."""
        if self.lane_offset_m == 0.0:
            return lat, lng
        return lateral_offset(lat, lng, heading, self.lane_offset_m)

    # -- tasks --------------------------------------------------------------
    async def _sensor_loop(self) -> None:
        async for ev in self.sensors.events():
            if isinstance(ev, CameraEvent):
                self.fusion.on_camera(ev.timestamp_ms, ev.lat, ev.lng, ev.hazard_type)
            elif isinstance(ev, ImuEvent):
                hazard = self.fusion.on_imu(ev.timestamp_ms, ev.z_g)
                if hazard is not None:
                    await self._broadcast_local(hazard)

    async def _broadcast_local(self, hazard) -> None:
        now = self.clock.now_ms()
        _, _, heading = self.motion.state_at(now)
        pkt = self.consensus.on_local_validation(
            hazard.lat, hazard.lng, hazard.impact_gz, self.speed_kmh, heading, now
        )
        await self.transport.broadcast(protocol.serialize(pkt))
        self.broadcast_count += 1
        self.broadcasts.append(pkt)
        self._log_packet("TX", pkt, now)
        self.log.info(
            "VALIDATED %s gz=%.1f @ %s -> broadcast",
            hazard.hazard_type, hazard.impact_gz, grid_id(hazard.lat, hazard.lng),
        )
        # Re-broadcast for HAZARD_REBROADCAST_DURATION_MS so cars entering range
        # during that window still receive the alert (no central relay needed).
        asyncio.create_task(
            self._rebroadcast_hazard(pkt),
            name=f"{self.id}-rebroadcast-{grid_id(hazard.lat, hazard.lng)}",
        )

    async def _rebroadcast_hazard(self, pkt: dict) -> None:
        """Repeat a locally detected hazard packet at fixed intervals for a short window."""
        deadline_ms = self.clock.now_ms() + protocol.HAZARD_REBROADCAST_DURATION_MS
        serialized = protocol.serialize(pkt)
        while self.clock.now_ms() < deadline_ms and self._running:
            await self.clock.sleep_ms(protocol.HAZARD_REBROADCAST_INTERVAL_MS)
            if self.clock.now_ms() >= deadline_ms:
                break
            await self.transport.broadcast(serialized)
            self.broadcast_count += 1

    async def _ambulance_broadcast_loop(self) -> None:
        """Periodically broadcast this vehicle's position as an emergency vehicle."""
        while self._running:
            await self.clock.sleep_ms(protocol.AMBULANCE_BROADCAST_INTERVAL_MS)
            now = self.clock.now_ms()
            lat, lng, heading = self.motion.state_at(now)
            lat, lng = self._offset_position(lat, lng, heading)
            pkt = protocol.make_v2v_packet(
                device_id=self.id,
                timestamp=now,
                lat=lat, lng=lng,
                speed_kmh=self.speed_kmh,
                heading_deg=heading,
                alert_level=protocol.ALERT_CRITICAL,
                is_ambulance=True,
            )
            await self.transport.broadcast(protocol.serialize(pkt))
            self._log_packet("TX", pkt, now)

    async def _telemetry_broadcast_loop(self) -> None:
        """Periodic position heartbeat so peers can run blind spot detection."""
        while self._running:
            await self.clock.sleep_ms(protocol.TELEMETRY_BROADCAST_INTERVAL_MS)
            now = self.clock.now_ms()
            lat, lng, heading = self.motion.state_at(now)
            lat, lng = self._offset_position(lat, lng, heading)
            pkt = protocol.make_v2v_packet(
                device_id=self.id,
                timestamp=now,
                lat=lat, lng=lng,
                speed_kmh=self.speed_kmh,
                heading_deg=heading,
                alert_level=protocol.ALERT_IDLE,
            )
            await self.transport.broadcast(protocol.serialize(pkt))

    async def _aging_loop(self) -> None:
        while self._running:
            await self.clock.sleep_ms(500)
            now = self.clock.now_ms()
            self.fusion.expire_stale(now)          # drop lone shadows on time
            for gid in self.consensus.sweep_expired(now):
                self.log.debug("aged out hazard %s", gid)
            self.emergency_map.sweep_expired(now)
            self.peer_map.sweep_expired(now)

    async def _status_loop(self) -> None:
        """~10 Hz: detect confirmations, track arrivals, compute the warning."""
        while self._running:
            await self.clock.sleep_ms(100)
            now = self.clock.now_ms()
            lat, lng, heading = self.motion.state_at(now)

            for hz in self.hazard_map.values():
                if hz["state"] == protocol.STATE_CONFIRMED and hz["grid_id"] not in self._confirmed_seen:
                    self._confirmed_seen.add(hz["grid_id"])
                    self.confirmations_log.append((now, hz["grid_id"]))
                    self.log.info(
                        "CONFIRMED %s by %d reporters %s",
                        hz["grid_id"], len(hz["reporters"]), sorted(hz["reporters"]),
                    )

            my_cell = grid_id(lat, lng)
            if my_cell in self.hazard_map and my_cell not in self.reached_ms:
                self.reached_ms[my_cell] = now

            new_warning = compute_warning(self.hazard_map, lat, lng, heading)
            prev_gid = self.warning["grid_id"] if self.warning else None
            if new_warning and new_warning["grid_id"] != prev_gid:
                self.warnings_log.append((now, new_warning))
                self.log.info(
                    "HAZARD AHEAD %s - %.0f m - SLOW DOWN",
                    new_warning["hazard_type"], new_warning["distance_m"],
                )
                if self.voice:
                    self.voice.enqueue(vg.ALERT_POTHOLE)
            self.warning = new_warning
            if self.warning:
                self.throttler.submit(
                    at.ALERT_POTHOLE_CONFIRMED,
                    payload={"distance_m": self.warning["distance_m"]},
                )

            # Emergency routing & lane clearance.
            self.emergency_alert = compute_emergency_alert(
                self.emergency_map, lat, lng
            )
            new_lc = compute_lane_clearance(
                self.emergency_map, lat, lng, heading, self.speed_kmh
            )
            if new_lc and (not self.lane_clearance or
                           new_lc["ambulance_id"] != self.lane_clearance["ambulance_id"]):
                self.lane_clearance_log.append((now, new_lc))
                self.log.info(
                    "CLEAR LANE - %s approaching - %.0f m - ETA %.1f s",
                    new_lc["ambulance_id"], new_lc["distance_m"], new_lc["eta_s"],
                )
                if self.voice:
                    self.voice.enqueue(vg.ALERT_AMBULANCE)
            self.lane_clearance = new_lc
            if self.lane_clearance:
                self.throttler.submit(
                    at.ALERT_LANE_CLEARANCE,
                    payload={"ambulance_id": self.lane_clearance["ambulance_id"]},
                )

            # High-speed vehicle detection.
            new_hs = compute_high_speed_vehicles(self.peer_map, self.id, lat, lng)
            new_hs_ids = {v["vehicle_id"] for v in new_hs}
            for v_info in new_hs:
                if v_info["vehicle_id"] not in self._high_speed_set:
                    self.high_speed_log.append((now, v_info))
                    self.log.warning(
                        "HIGH SPEED VEHICLE - %s - %.0f km/h - %.0f m - %s",
                        v_info["vehicle_id"], v_info["speed_kmh"],
                        v_info["distance_m"], v_info["tier"],
                    )
                    if self.voice:
                        self.voice.enqueue(vg.ALERT_COLLISION)
            self._high_speed_set = new_hs_ids
            self.high_speed_vehicles = new_hs
            if self.high_speed_vehicles:
                self.throttler.submit(
                    at.ALERT_COLLISION,
                    payload=self.high_speed_vehicles[0],
                )

            # Forward collision warning.
            new_cw = compute_collision_warnings(
                self.peer_map, self.id, lat, lng, heading, self.speed_kmh
            )
            new_cw_ids = {w["vehicle_id"] for w in new_cw}
            for w_info in new_cw:
                if w_info["vehicle_id"] not in self._collision_warned_set:
                    self.collision_warning_log.append((now, w_info))
                    self.log.warning(
                        "COLLISION WARNING - %s ahead - %.0f m - TTC %.1f s",
                        w_info["vehicle_id"], w_info["distance_m"], w_info["ttc_s"],
                    )
                    if self.voice:
                        self.voice.enqueue(vg.ALERT_COLLISION)
            self._collision_warned_set = new_cw_ids
            self.collision_warnings = new_cw
            if self.collision_warnings:
                self.throttler.submit(
                    at.ALERT_COLLISION,
                    payload=self.collision_warnings[0],
                )

            # Trajectory forecasting: predict the path of every FCW-warned vehicle.
            peer_lookup = {e["device_id"]: e for e in self.peer_map.entries()}
            new_tf: dict[str, list] = {}
            for w in new_cw:
                peer = peer_lookup.get(w["vehicle_id"])
                if peer is None:
                    continue
                predicted = predict_trajectory(
                    peer["lat"], peer["lng"], peer["speed_kmh"],
                    peer["heading_deg"], horizon_s=5.0,
                )
                new_tf[w["vehicle_id"]] = predicted
                if w["vehicle_id"] not in self._trajectory_tracked_set:
                    self.trajectory_log.append((now, {
                        "vehicle_id": w["vehicle_id"],
                        "predicted_path": predicted,
                    }))
                    self.log.info(
                        "TRAJECTORY FORECAST - %s - %d points over 5 s",
                        w["vehicle_id"], len(predicted),
                    )
            self._trajectory_tracked_set = set(new_tf.keys())
            self.trajectory_forecasts = new_tf

            # Hard braking alert.
            self.braking_map.sweep_expired(now_ms=now)
            new_ba = compute_braking_alert(self.braking_map, lat, lng, heading)
            if new_ba and not self.braking_alert:
                self.braking_log.append((now, new_ba))
                self.log.warning(
                    "HARD BRAKING AHEAD - %s - %.0f m",
                    new_ba["vehicle_id"], new_ba["distance_m"],
                )
                if self.voice:
                    self.voice.enqueue(vg.ALERT_HARD_BRAKING)
            self.braking_alert = new_ba
            if self.braking_alert:
                self.throttler.submit(
                    at.ALERT_HARD_BRAKING,
                    payload=self.braking_alert,
                )

            # Throttle: surface the single highest-priority alert for the HUD.
            self.throttled_alert = self.throttler.tick()

    # -- dashboard state ----------------------------------------------------
    def snapshot(self) -> dict:
        """A full, JSON-serialisable state snapshot for the dashboard.

        This is the *only* thing the browser sees -- position, the local hazard
        map (with reporter counts + state), the current warning, and a recent
        packet feed. Rejected false positives are simply absent (they were never
        added to the map), which is exactly the story we want to show.
        """
        now = self.clock.now_ms()
        lat, lng, heading = self.motion.state_at(now)
        hazards = [
            {
                "grid_id": hz["grid_id"],
                "lat": hz["lat"],
                "lng": hz["lng"],
                "hazard_type": hz["hazard_type"],
                "severity": hz["severity"],
                "state": hz["state"],
                "reporters": sorted(hz["reporters"]),
                "reporter_count": len(hz["reporters"]),
            }
            for hz in self.hazard_map.values()
        ]
        return {
            "vehicle_id": self.id,
            "vehicle_type": self.vehicle_type,
            "is_ambulance": self.is_ambulance,
            "now_ms": now,
            "position": {"lat": lat, "lng": lng, "heading": heading},
            "warning": self.warning,
            "emergency_alert": self.emergency_alert,
            "lane_clearance": self.lane_clearance,
            "high_speed_vehicles": self.high_speed_vehicles,
            "collision_warnings": self.collision_warnings,
            "trajectory_forecasts": self.trajectory_forecasts,
            "braking_alert": self.braking_alert,
            "throttled_alert": self.throttled_alert,
            "hazards": hazards,
            "packet_log": list(self.packet_log),
            "road": self.world["road"],
            "bounds": self.world["bounds"],
            "threshold": protocol.CONSENSUS_THRESHOLD,
        }

    # -- lifecycle ----------------------------------------------------------
    async def run(
        self,
        *,
        max_sim_ms: Optional[int] = None,
        grace_ms: int = 1500,
        dashboard_port: Optional[int] = None,
        dashboard_html: Optional[str] = None,
    ) -> None:
        """Drive until the route is finished (plus a short grace) or max_sim_ms.

        If dashboard_port is given, also serve this node's live dashboard there.
        """
        self._running = True
        await self.transport.start()

        dashboard = None
        if dashboard_port is not None:
            # Imported lazily so the pure headless path never needs websockets.
            from dashboard_server import DashboardServer

            dashboard = DashboardServer(self.snapshot, dashboard_port, dashboard_html)
            await dashboard.start()
            self.log.info("dashboard at http://localhost:%d", dashboard_port)

        self.log.info("node online (factor x%.0f)", self.clock.factor)
        tasks = [
            asyncio.create_task(self._sensor_loop(), name=f"{self.id}-sensor"),
            asyncio.create_task(self._aging_loop(), name=f"{self.id}-aging"),
            asyncio.create_task(self._status_loop(), name=f"{self.id}-status"),
            asyncio.create_task(self._telemetry_broadcast_loop(), name=f"{self.id}-telemetry"),
        ]
        if self.is_ambulance:
            tasks.append(asyncio.create_task(
                self._ambulance_broadcast_loop(), name=f"{self.id}-amb"
            ))
        if self.voice:
            tasks.append(asyncio.create_task(
                self.voice.run(), name=f"{self.id}-voice"
            ))
        try:
            while True:
                await self.clock.sleep_ms(100)
                now = self.clock.now_ms()
                if max_sim_ms is not None and now >= max_sim_ms:
                    break
                if self.motion.finished_at(now):
                    await self.clock.sleep_ms(grace_ms)  # let final events settle
                    break
        finally:
            self._running = False
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if dashboard is not None:
                await dashboard.stop()
            await self.transport.close()
            self.log.info(
                "node offline: validated=%d broadcast=%d hazards=%d",
                self.fusion.validated_count, self.broadcast_count, len(self.hazard_map),
            )
