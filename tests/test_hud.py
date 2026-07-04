"""Driver-HUD tests.

The HUD is a display-only page (like the dashboards): it must be fully offline
and it must render from the *real* snapshot feed, so we assert both — it carries
no external assets, and it reads the actual snapshot fields the vehicle emits
(rather than any hard-coded/faked data).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

WEB = os.path.join(os.path.dirname(__file__), "..", "web")
SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
HUD = os.path.join(WEB, "hud.html")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


class OfflineHudTest(unittest.TestCase):
    FORBIDDEN = ("http://", "https://", "//cdn", "googleapis", "unpkg",
                 "jsdelivr", "integrity=", "cloudflare")

    def test_hud_html_is_offline(self):
        text = read(HUD).lower()
        for token in self.FORBIDDEN:
            self.assertNotIn(token, text, f"hud.html references external asset: {token!r}")


class WiredToRealFeedTest(unittest.TestCase):
    """Guard that the HUD stays driven by the vehicle's real snapshot fields."""

    def test_reads_real_snapshot_fields(self):
        text = read(HUD)
        for field in ("vehicle_id", "position", "warning", "hazards",
                      "packet_log", "reporter_count", "threshold"):
            self.assertIn(field, text, f"hud.html no longer reads snapshot field {field!r}")

    def test_connects_over_websocket(self):
        text = read(HUD)
        self.assertIn("WebSocket", text)
        self.assertIn("ws://localhost:", text)

    def test_grid_key_matches_protocol_resolution(self):
        # HUD labels the current cell; it must use the same ~11 m (4 dp) grid.
        from protocol import GRID_DECIMALS
        self.assertEqual(GRID_DECIMALS, 4)
        self.assertIn("toFixed(4)", read(HUD))


class HudLauncherTest(unittest.TestCase):
    def test_launcher_exists_and_imports(self):
        # Importing the launcher module must not start a server (guarded by
        # __main__), and it must point at the real hud.html.
        sys.path.insert(0, SCRIPTS)
        import hud as hud_launcher
        self.assertTrue(os.path.exists(hud_launcher.HUD_HTML))
        self.assertEqual(os.path.basename(hud_launcher.HUD_HTML), "hud.html")


if __name__ == "__main__":
    unittest.main(verbosity=2)
