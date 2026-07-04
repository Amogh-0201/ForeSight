"""ForeSight V2V — sensor fusion (camera + IMU -> validated hazard).

Fusion core: a real pothole leaves *two* correlated traces close in time -- the
camera sees a defect AND the wheels feel a jolt. Either signal alone is noise:

  * a lone camera hit  = a shadow / paint / discolouration  -> reject
  * a lone jolt        = a speed bump / expansion joint      -> discard

We keep a short FIFO of recent camera detections. When a jolt arrives we look
back over that window: a camera hit within FUSION_WINDOW_MS validates a hazard;
otherwise the jolt is a lone bump. Camera hits that never get a matching jolt
age out of the window and are rejected as lone shadows.

No I/O here -- this consumes timestamped sensor events and emits validated
hazards (or nothing). Counters are exposed so acceptance tests can assert the
exact number of validations and rejections.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

from protocol import FUSION_WINDOW_MS, IMU_JOLT_THRESHOLD_G


@dataclass(frozen=True)
class ValidatedHazard:
    lat: float
    lng: float
    hazard_type: str
    severity: int          # clamp(round(z_g), 1, 5) — derived from impact_gz
    impact_gz: float       # raw z-axis g-force of the jolt (carried on the wire)
    timestamp_ms: int      # time of the jolt that validated it


def _clamp_severity(z_g: float) -> int:
    return max(1, min(5, round(z_g)))


class FusionEngine:
    """Time-window fusion of camera detections against IMU jolts."""

    def __init__(
        self,
        window_ms: int = FUSION_WINDOW_MS,
        jolt_threshold_g: float = IMU_JOLT_THRESHOLD_G,
    ) -> None:
        self.window_ms = window_ms
        self.jolt_threshold_g = jolt_threshold_g
        # FIFO of pending camera hits: each is a dict {ts, lat, lng, hazard_type}.
        self._cameras: deque[dict[str, Any]] = deque()

        # Acceptance metrics.
        self.validated_count = 0        # camera+jolt matches (real potholes)
        self.rejected_camera_count = 0  # lone shadows that aged out
        self.discarded_jolt_count = 0   # lone bumps with no camera

    @property
    def rejected_count(self) -> int:
        """Total false positives dropped (lone shadows + lone bumps)."""
        return self.rejected_camera_count + self.discarded_jolt_count

    # -- event handlers -----------------------------------------------------
    def on_camera(
        self, timestamp_ms: int, lat: float, lng: float, hazard_type: str
    ) -> None:
        """A camera flagged a possible defect. Queue it, pending a jolt."""
        self._expire_older_than(timestamp_ms)
        self._cameras.append(
            {"ts": timestamp_ms, "lat": lat, "lng": lng, "hazard_type": hazard_type}
        )

    def on_imu(self, timestamp_ms: int, z_g: float) -> Optional[ValidatedHazard]:
        """An IMU reading arrived. Only a supra-threshold spike is a "jolt".

        Returns a ValidatedHazard when a queued camera hit corroborates the
        jolt within the fusion window; otherwise None (sub-threshold reading,
        or a lone bump).
        """
        if z_g < self.jolt_threshold_g:
            return None  # ordinary road vibration, not a jolt -- ignore silently

        self._expire_older_than(timestamp_ms)

        # Oldest-first: the first still-fresh camera hit corroborates the jolt.
        if self._cameras:
            cam = self._cameras.popleft()
            self.validated_count += 1
            return ValidatedHazard(
                lat=cam["lat"],
                lng=cam["lng"],
                hazard_type=cam["hazard_type"],
                severity=_clamp_severity(z_g),
                impact_gz=z_g,
                timestamp_ms=timestamp_ms,
            )

        # A jolt with nothing queued = a lone bump.
        self.discarded_jolt_count += 1
        return None

    def expire_stale(self, now_ms: int) -> None:
        """Drop camera hits older than the window (lone shadows).

        The node calls this each tick so a lone camera is rejected on time even
        when no later jolt arrives to trigger pruning.
        """
        self._expire_older_than(now_ms)

    # -- internals ----------------------------------------------------------
    def _expire_older_than(self, now_ms: int) -> None:
        """Pop any camera hit whose age exceeds the fusion window.

        Every eviction here is, by definition, a camera hit that never found a
        jolt -- i.e. a rejected lone shadow. This is the single place they are
        counted, so a hit is never double-counted.
        """
        while self._cameras and (now_ms - self._cameras[0]["ts"]) > self.window_ms:
            self._cameras.popleft()
            self.rejected_camera_count += 1
