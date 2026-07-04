"""M1 tests — unified V2V packet build / serialize / parse / validation.
Also covers M1a: HMAC-SHA256 "auth_hash" signing (sign_packet / serialize)
and verification (parse) — see ProtocolAuthenticationTest below.
"""

import hmac
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import protocol
from protocol import ProtocolError, make_v2v_packet, parse, serialize


def sample_packet():
    return make_v2v_packet(
        device_id="TRUCK_01",
        timestamp=1719850000123,
        lat=18.52051,
        lng=73.85249,
        speed_kmh=45.5,
        heading_deg=45.0,
        alert_level=protocol.ALERT_ATTENTION,
        pothole_detected=True,
        impact_gz=3.1,
    )


class ProtocolRoundTripTest(unittest.TestCase):
    def test_round_trip_equal(self):
        pkt = sample_packet()
        # serialize() signs the packet, so parse(serialize(pkt)) includes auth_hash.
        # sign_packet(pkt) is the correct expected value — the signed version of pkt.
        self.assertEqual(parse(serialize(pkt)), protocol.sign_packet(pkt))

    def test_packet_is_small_and_compact(self):
        raw = serialize(sample_packet())
        # The unified packet carries all three feature blocks plus the auth_hash
        # signature; it stays comfortably within a UDP/LAN datagram (~0.55 KB).
        # (A 250-byte ESP-NOW frame is a hardware follow-up — see serialize()'s note.)
        self.assertLess(len(raw), 600, "packet is unexpectedly large")
        # compact separators: no ", " or ": " spacing
        self.assertNotIn(b", ", raw)
        self.assertNotIn(b": ", raw)

    def test_blocks_and_alert_level_present(self):
        pkt = sample_packet()
        self.assertEqual(pkt["system_alert_level"], protocol.ALERT_ATTENTION)
        self.assertTrue(pkt["sensors"]["pothole_detected"])
        for block in ("telemetry", "sensors", "emergency_status", "proxy_perception"):
            self.assertIn(block, pkt)

    def test_hazard_label_is_derived(self):
        self.assertEqual(protocol.packet_hazard_label(sample_packet()), protocol.HAZARD_POTHOLE)
        idle = make_v2v_packet("X", 1, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(protocol.packet_hazard_label(idle), "TELEMETRY")

    def test_severity_from_gz(self):
        self.assertEqual(protocol.severity_from_gz(3.1), 3)
        self.assertEqual(protocol.severity_from_gz(9.9), 5)   # clamps high
        self.assertEqual(protocol.severity_from_gz(0.2), 1)   # clamps low


class ProtocolValidationTest(unittest.TestCase):
    def test_rejects_bad_json(self):
        with self.assertRaises(ProtocolError):
            parse(b"{not json")

    def test_rejects_non_object(self):
        with self.assertRaises(ProtocolError):
            parse(b"[1,2,3]")

    def test_rejects_missing_top_field(self):
        pkt = sample_packet()
        del pkt["device_id"]
        with self.assertRaises(ProtocolError):
            parse(serialize(pkt))

    def test_rejects_missing_block(self):
        pkt = sample_packet()
        del pkt["telemetry"]
        with self.assertRaises(ProtocolError):
            parse(serialize(pkt))

    def test_rejects_missing_nested_field(self):
        pkt = sample_packet()
        del pkt["sensors"]["impact_gz"]
        with self.assertRaises(ProtocolError):
            parse(serialize(pkt))

    def test_rejects_wrong_field_type(self):
        pkt = sample_packet()
        pkt["telemetry"]["latitude"] = "north"
        with self.assertRaises(ProtocolError):
            parse(serialize(pkt))

    def test_rejects_bool_where_number_expected(self):
        pkt = sample_packet()
        pkt["sensors"]["impact_gz"] = True  # bool is an int subclass; must reject
        with self.assertRaises(ProtocolError):
            parse(serialize(pkt))

    def test_rejects_non_bool_where_flag_expected(self):
        pkt = sample_packet()
        pkt["sensors"]["pothole_detected"] = 1  # must be a real bool
        with self.assertRaises(ProtocolError):
            parse(serialize(pkt))

    def test_rejects_alert_level_out_of_range(self):
        pkt = sample_packet()
        pkt["system_alert_level"] = 5
        with self.assertRaises(ProtocolError):
            parse(serialize(pkt))

    def test_rejects_foreign_packet(self):
        # A well-formed but foreign datagram (no V2V structure, no auth_hash) is dropped.
        with self.assertRaises(ProtocolError):
            parse(b'{"hello":"world"}')


class ProtocolAuthenticationTest(unittest.TestCase):
    """M1a — HMAC-SHA256 packet authentication (auth_hash).

    Every test here uses an otherwise-valid packet so ProtocolError can only
    come from the signature check, not structural validation.
    """

    def _raw_with_auth_hash(self, packet: dict, auth_hash) -> bytes:
        """Build wire bytes with auth_hash forced to a specific value (or removed),
        WITHOUT going through sign_packet() — simulates an attacker without V2V_PSK."""
        packet = dict(packet)
        if auth_hash is None:
            packet.pop("auth_hash", None)
        else:
            packet["auth_hash"] = auth_hash
        return json.dumps(packet, separators=(",", ":")).encode("utf-8")

    def test_valid_signature_passes(self):
        parsed = parse(serialize(sample_packet()))
        self.assertIn("auth_hash", parsed)
        self.assertIsInstance(parsed["auth_hash"], str)
        self.assertEqual(len(parsed["auth_hash"]), 64)   # HMAC-SHA256 hex = 64 chars
        int(parsed["auth_hash"], 16)   # raises ValueError if not valid hex

    def test_sign_packet_is_deterministic(self):
        pkt = sample_packet()
        self.assertEqual(
            protocol.sign_packet(pkt)["auth_hash"],
            protocol.sign_packet(pkt)["auth_hash"],
        )

    def test_missing_auth_hash_rejected(self):
        signed = protocol.sign_packet(sample_packet())
        raw = self._raw_with_auth_hash(signed, auth_hash=None)
        with self.assertRaises(ProtocolError) as ctx:
            parse(raw)
        self.assertIn("auth_hash", str(ctx.exception))

    def test_non_string_auth_hash_rejected(self):
        signed = protocol.sign_packet(sample_packet())
        raw = self._raw_with_auth_hash(signed, auth_hash=12345)
        with self.assertRaises(ProtocolError):
            parse(raw)

    def test_wrong_signature_rejected(self):
        signed = protocol.sign_packet(sample_packet())
        raw = self._raw_with_auth_hash(signed, auth_hash="a" * 64)
        with self.assertRaises(ProtocolError) as ctx:
            parse(raw)
        self.assertIn("signature mismatch", str(ctx.exception))

    def test_tampered_payload_rejected(self):
        """Changing any field after signing must invalidate the signature."""
        signed = protocol.sign_packet(sample_packet())
        signed["device_id"] = "EVIL_NODE"
        raw = json.dumps(signed, separators=(",", ":")).encode("utf-8")
        with self.assertRaises(ProtocolError):
            parse(raw)

    def test_auth_hash_excluded_from_signed_payload(self):
        """Re-signing must produce the same digest regardless of existing auth_hash."""
        pkt = sample_packet()
        pkt["auth_hash"] = "garbage"
        self.assertEqual(
            protocol.sign_packet(pkt)["auth_hash"],
            protocol.sign_packet(sample_packet())["auth_hash"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
