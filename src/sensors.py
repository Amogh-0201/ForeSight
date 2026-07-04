"""ForeSight V2V — sensor sources.

`SensorSource` is the clean seam the whole "simulation -> real vehicle" story
rests on: it yields a stream of `CameraEvent` / `ImuEvent` objects, and nothing
downstream (fusion, consensus, transport) knows or cares whether those came
from a simulator or a real MPU-6050 + webcam. Swap the source, keep the brain.

`SimulatedSensorSource` is the prototype's source. It watches the vehicle's
position and, when the vehicle passes a world feature, reproduces what real
sensors would emit:

  * a camera hit at that spot -- only if the feature is visually detectable
    (`camera: true`), and
  * a wheel jolt `WHEEL_DELAY_MS` later, with the feature's g-force -- always
    (the wheels feel every feature, pothole or bump).

That timing (camera first, jolt just after) is precisely what fusion keys on.
Detection coordinates carry a few metres of GPS jitter, snapped later by the
spatial grid, so independent vehicles still agree on the cell.
"""

from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Optional

from protocol import DETECT_RADIUS_M, GPS_JITTER_M, WHEEL_DELAY_MS


@dataclass(frozen=True)
class CameraEvent:
    timestamp_ms: int
    lat: float
    lng: float
    hazard_type: str


@dataclass(frozen=True)
class ImuEvent:
    timestamp_ms: int
    z_g: float


class SensorSource:
    """Interface: an async stream of Camera/IMU events.

    A real implementation (Phase 2) reads hardware and yields the same types.
    """

    async def events(self) -> AsyncIterator[object]:  # pragma: no cover
        raise NotImplementedError
        yield  # pragma: no cover  (marks this as an async generator)


class SimulatedSensorSource(SensorSource):
    def __init__(
        self,
        features: list[dict],
        position_fn: Callable[[], tuple[float, float]],
        clock,
        *,
        detect_radius_m: float = DETECT_RADIUS_M,
        wheel_delay_ms: int = WHEEL_DELAY_MS,
        gps_jitter_m: float = GPS_JITTER_M,
        tick_ms: int = 25,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.features = features
        self.position_fn = position_fn
        self.clock = clock
        self.detect_radius_m = detect_radius_m
        self.wheel_delay_ms = wheel_delay_ms
        self.gps_jitter_m = gps_jitter_m
        self.tick_ms = tick_ms
        self.rng = rng or random.Random()

        self._triggered: set[str] = set()          # fire each feature once per pass
        self._queue: asyncio.Queue = asyncio.Queue()
        self._bg: list[asyncio.Task] = []

    async def events(self) -> AsyncIterator[object]:
        """Yield Camera/IMU events as the vehicle drives past features."""
        watcher = asyncio.create_task(self._watch())
        self._bg.append(watcher)
        try:
            while True:
                yield await self._queue.get()
        finally:
            for task in self._bg:
                task.cancel()

    # --- internals ---------------------------------------------------------
    async def _watch(self) -> None:
        """Trigger a feature the first time the vehicle's path passes within range.

        We test the *segment travelled* since the last tick, not just the current
        point, so a scheduling hiccup that jumps the position several metres can
        never skip a feature (which sampling a single point could).
        """
        prev = self.position_fn()
        while True:
            await self.clock.sleep_ms(self.tick_ms)
            cur = self.position_fn()
            for feature in self.features:
                if feature["id"] in self._triggered:
                    continue
                if self._segment_distance_m(prev, cur, feature) <= self.detect_radius_m:
                    self._triggered.add(feature["id"])
                    self._trigger(feature)
            prev = cur

    def _trigger(self, feature: dict) -> None:
        now = self.clock.now_ms()
        # Camera only fires for visually-detectable features (real potholes,
        # and the deceptive shadow). Jitter is applied around the feature's
        # true location so all vehicles hash it to the same grid cell.
        if feature.get("camera"):
            jlat, jlng = self._jitter(feature["lat"], feature["lng"])
            self._queue.put_nowait(CameraEvent(now, jlat, jlng, feature["type"]))
        # The wheels feel *every* feature. We model the wheel delay as an exact
        # sim-time OFFSET on the event's timestamp (jolt = camera + WHEEL_DELAY_MS)
        # and deliver it promptly, rather than waiting a real WHEEL_DELAY_MS. This
        # keeps the camera/jolt gap exactly right for fusion regardless of how the
        # OS scheduler jitters the wall clock -- the source of earlier flakiness.
        z_g = float(feature["imu_g"]) + self.rng.uniform(-0.05, 0.05)
        self._queue.put_nowait(ImuEvent(now + self.wheel_delay_ms, z_g))

    def _segment_distance_m(self, a, b, feature) -> float:
        """Closest distance (m) from `feature` to the segment a->b (local planar)."""
        flat, flng = feature["lat"], feature["lng"]
        mx = 111_111.0 * math.cos(math.radians(flat))  # metres per degree lng here

        def to_m(p):
            return ((p[1] - flng) * mx, (p[0] - flat) * 111_111.0)

        ax, ay = to_m(a)
        bx, by = to_m(b)
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        if seg2 == 0.0:
            return math.hypot(ax, ay)
        t = -(ax * dx + ay * dy) / seg2
        t = max(0.0, min(1.0, t))
        return math.hypot(ax + t * dx, ay + t * dy)

    def _jitter(self, lat: float, lng: float) -> tuple[float, float]:
        dm_lat = self.rng.uniform(-self.gps_jitter_m, self.gps_jitter_m)
        dm_lng = self.rng.uniform(-self.gps_jitter_m, self.gps_jitter_m)
        dlat = dm_lat / 111_111.0
        dlng = dm_lng / (111_111.0 * math.cos(math.radians(lat)))
        return lat + dlat, lng + dlng
