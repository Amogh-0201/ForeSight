"""ForeSight V2V — wire protocol + tunable constants.

This module is the single source of truth for:
  * every tunable parameter of the system (Section 7 of the spec), and
  * the on-the-wire **unified V2V packet**: how to build it, serialize it to
    compact bytes, and parse/validate incoming bytes back into a dict.

The wire format is the shared V2V telemetry packet every node broadcasts
(``docs/V2V_Overall_JSON_idea.pdf``). One packet type carries all three
features: a ``system_alert_level`` throttles transmission (0 idle / 1 attention
/ 2 critical), and the ``sensors`` / ``emergency_status`` / ``proxy_perception``
blocks say *what* is being reported. For Feature 1 (pothole mapping) a node
broadcasts ``sensors.pothole_detected = true`` at level 1; a receiver derives
the hazard's grid cell from the sender's ``telemetry`` position and treats the
sender's ``device_id`` as the reporter. ``hazard_type`` and ``severity`` are
therefore *derived* (POTHOLE, and ``severity_from_gz(impact_gz)``) rather than
sent — nothing that is broadcast is ever a shadow or a bump.

Keeping all knobs here means demo-day tuning happens in exactly one file.
No I/O happens in this module — it only turns Python dicts into bytes and back.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

# ---------------------------------------------------------------------------
# Tunable parameters (Section 7). Change these here and nowhere else.
# ---------------------------------------------------------------------------
IMU_JOLT_THRESHOLD_G = 2.5      # z-axis spike above this counts as a "jolt"
FUSION_WINDOW_MS = 250          # camera & jolt must occur within this to validate
WHEEL_DELAY_MS = 120            # sim: jolt fires this long after the camera sees it
CONSENSUS_THRESHOLD = 3         # distinct reporters needed to CONFIRM a hazard
GRID_DECIMALS = 4               # GPS rounding -> ~11 m cells (robust to GPS noise)
HAZARD_TTL_MS = 120_000         # drop a hazard with no fresh report for this long
HAZARD_REBROADCAST_DURATION_MS = 2_000   # keep re-broadcasting a local detection for this long
HAZARD_REBROADCAST_INTERVAL_MS = 250     # interval between re-broadcasts (~8 packets per detection)
WARN_LOOKAHEAD_M = 150          # warn if a CONFIRMED hazard is within this far ahead
DETECT_RADIUS_M = 8             # sim: a vehicle "encounters" a feature within this radius
UDP_PORT = 50505                # fixed V2V broadcast port
GPS_JITTER_M = 3                # sim: random noise added to each detection's coordinates
AMBULANCE_BROADCAST_INTERVAL_MS = 500  # how often an ambulance re-announces its position
TELEMETRY_BROADCAST_INTERVAL_MS = 1_000  # periodic position heartbeat for all vehicles (blind spot)

# Pre-Shared Key for HMAC-SHA256 packet authentication. Every node in the mesh
# must be provisioned with the same key (flashed into ESP32 firmware / stored in
# a Pi5 config file). For the prototype it's a literal here; in production this
# must come from a secure config/secret store and never be committed to source control.
V2V_PSK = b"TataEdgeSec2026"

# ---------------------------------------------------------------------------
# Packet / state vocabulary.
# ---------------------------------------------------------------------------
STATE_PENDING = "PENDING"
STATE_CONFIRMED = "CONFIRMED"

# system_alert_level: throttles how much a node transmits. Idle nodes stay quiet
# to keep the shared channel clear; a sensor event raises the level and unlocks
# richer/faster broadcasting. (Congestion control matters on a real radio; in
# the laptop sim it is carried faithfully so Features 2-3 build on it unchanged.)
ALERT_IDLE = 0        # cruising, road safe — full packets suppressed
ALERT_ATTENTION = 1   # a hazard/vehicle event — broadcast rich telemetry
ALERT_CRITICAL = 2    # confirmed intersecting path — high-priority interrupt

# Derived hazard labels (never sent on the wire — inferred from which block is
# active). Everything broadcast for Feature 1 is, by construction, a pothole.
HAZARD_POTHOLE = "POTHOLE"

_NUM = (int, float)

# The unified packet contract. parse() rejects anything that does not match it,
# which is also how a node tells one of our datagrams from foreign/corrupt noise.
_TOP_FIELDS: dict[str, tuple[type, ...]] = {
    "device_id": (str,),
    "timestamp": (int,),
    "system_alert_level": (int,),
    "auth_hash": (str,),
}
_BLOCK_FIELDS: dict[str, dict[str, tuple[type, ...]]] = {
    "telemetry": {
        "latitude": _NUM, "longitude": _NUM,
        "speed_kmh": _NUM, "heading_deg": _NUM,
    },
    "sensors": {
        "pothole_detected": (bool,),
        "impact_gz": _NUM,
        "hard_braking_detected": (bool,),
    },
    "emergency_status": {
        "is_ambulance": (bool,),
    },
    "proxy_perception": {
        "legacy_car_detected": (bool,),
        "target_est_latitude": _NUM, "target_est_longitude": _NUM,
        "target_est_speed": _NUM, "target_est_heading_deg": _NUM,
    },
}


def severity_from_gz(gz: float) -> int:
    """Map a vertical g-force to a 1-5 severity. severity = clamp(round(gz),1,5)."""
    return max(1, min(5, round(gz)))


def make_v2v_packet(
    device_id: str,
    timestamp: int,
    lat: float,
    lng: float,
    speed_kmh: float,
    heading_deg: float,
    *,
    alert_level: int = ALERT_IDLE,
    pothole_detected: bool = False,
    impact_gz: float = 1.0,
    hard_braking_detected: bool = False,
    is_ambulance: bool = False,
    legacy_car_detected: bool = False,
    target_est_latitude: float = 0.0,
    target_est_longitude: float = 0.0,
    target_est_speed: float = 0.0,
    target_est_heading_deg: float = 0.0,
) -> dict[str, Any]:
    """Build a unified V2V telemetry packet as a plain dict.

    The three feature blocks are always present (defaulted) so the schema is
    stable; callers set only the block relevant to what they are reporting.
    """
    return {
        "device_id": device_id,
        "timestamp": int(timestamp),
        "system_alert_level": int(alert_level),
        "telemetry": {
            "latitude": lat,
            "longitude": lng,
            "speed_kmh": speed_kmh,
            "heading_deg": heading_deg,
        },
        "sensors": {
            "pothole_detected": bool(pothole_detected),
            "impact_gz": float(impact_gz),
            "hard_braking_detected": bool(hard_braking_detected),
        },
        "emergency_status": {
            "is_ambulance": bool(is_ambulance),
        },
        "proxy_perception": {
            "legacy_car_detected": bool(legacy_car_detected),
            "target_est_latitude": target_est_latitude,
            "target_est_longitude": target_est_longitude,
            "target_est_speed": target_est_speed,
            "target_est_heading_deg": target_est_heading_deg,
        },
    }


def packet_hazard_label(packet: dict[str, Any]) -> str:
    """Human/UI label for what a packet is reporting (derived, never sent).

    Precedence mirrors the demo narrative: an active pothole flag is the
    Feature-1 story; the emergency/proxy blocks light up for Features 2-3.
    """
    if packet["sensors"]["pothole_detected"]:
        return HAZARD_POTHOLE
    if packet["emergency_status"]["is_ambulance"]:
        return "AMBULANCE"
    if packet["proxy_perception"]["legacy_car_detected"]:
        return "LEGACY_CAR"
    return "TELEMETRY"


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    """Deterministic byte encoding for HMAC signing/verification.

    Sorted keys + compact separators ensure the same bytes regardless of dict
    insertion order — signer and verifier must agree on exactly what was signed.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_packet(packet_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `packet_dict` with a fresh top-level "auth_hash".

    Any pre-existing "auth_hash" is excluded from the value being signed and
    overwritten in the output. HMAC-SHA256 over the canonical byte encoding,
    keyed by V2V_PSK, stored as a hex string.
    """
    payload = {k: v for k, v in packet_dict.items() if k != "auth_hash"}
    digest = hmac.new(V2V_PSK, _canonical_bytes(payload), hashlib.sha256).hexdigest()
    signed = dict(packet_dict)
    signed["auth_hash"] = digest
    return signed


def serialize(packet: dict[str, Any]) -> bytes:
    """Sign and encode a packet as compact JSON bytes.

    Signing happens here so every broadcast automatically gets authentication —
    there is no way to send an unsigned packet through this function.
    """
    return json.dumps(sign_packet(packet), separators=(",", ":")).encode("utf-8")


class ProtocolError(ValueError):
    """Raised when incoming bytes are not a valid, authentically-signed V2V packet."""


def _type_ok(value: Any, types: tuple[type, ...]) -> bool:
    """Type check that treats bool as its own type, not an int.

    JSON/Python make ``bool`` a subclass of ``int``; a boolean must satisfy
    exactly the bool fields and be rejected everywhere a real number is wanted.
    """
    if types == (bool,):
        return isinstance(value, bool)
    return not isinstance(value, bool) and isinstance(value, types)


def parse(data: bytes) -> dict[str, Any]:
    """Decode + validate incoming bytes into a unified V2V packet dict.

    Raises ProtocolError on malformed JSON, missing top-level fields or blocks,
    an out-of-range alert level, or any wrong field type. Callers on the receive
    path catch this and simply drop the datagram — a hostile or corrupt packet
    (or a foreign one that lacks our structure) must never crash a node.
    """
    try:
        packet = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProtocolError(f"undecodable packet: {exc}") from exc

    if not isinstance(packet, dict):
        raise ProtocolError("packet is not a JSON object")

    for field, types in _TOP_FIELDS.items():
        if field not in packet:
            raise ProtocolError(f"missing field: {field!r}")
        if not _type_ok(packet[field], types):
            raise ProtocolError(f"bad type for field {field!r}: {packet[field]!r}")

    if not 0 <= packet["system_alert_level"] <= 2:
        raise ProtocolError(
            f"system_alert_level out of range: {packet['system_alert_level']}"
        )

    # Signature verification — done before block validation so a forged packet
    # is rejected early. hmac.compare_digest runs in constant time to prevent
    # a timing side-channel that would otherwise let an attacker forge byte-by-byte.
    payload = {k: v for k, v in packet.items() if k != "auth_hash"}
    expected = hmac.new(V2V_PSK, _canonical_bytes(payload), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, packet["auth_hash"]):
        raise ProtocolError("invalid auth_hash: signature mismatch (possible spoofed packet)")

    for block, fields in _BLOCK_FIELDS.items():
        if block not in packet:
            raise ProtocolError(f"missing block: {block!r}")
        sub = packet[block]
        if not isinstance(sub, dict):
            raise ProtocolError(f"block {block!r} is not an object")
        for field, types in fields.items():
            if field not in sub:
                raise ProtocolError(f"missing field: {block}.{field}")
            if not _type_ok(sub[field], types):
                raise ProtocolError(
                    f"bad type for field {block}.{field}: {sub[field]!r}"
                )

    return packet
