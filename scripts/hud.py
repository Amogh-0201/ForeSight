"""ForeSight V2V — serve driver HUDs (display only).

Three HUDs are available:

    hud          web/hud.html              Pothole detection (live WebSocket)
    emergency    web/hud-emergency.html    Emergency routing & lane clearance (animated demo)
    trajectory   web/hud-trajectory.html   Trajectory forecast & FCW (animated demo)

Usage:
    python run_demo.py               # start the swarm (needed for 'hud' mode)
    python scripts/hud.py            # pothole HUD, attaches to CAR_04 on :8804
    python scripts/hud.py --mode emergency    # emergency routing animated demo
    python scripts/hud.py --mode trajectory   # trajectory/FCW animated demo
    python scripts/hud.py --ws-port 8801      # pothole HUD for TRUCK_01
"""

from __future__ import annotations

import argparse
import http.server
import os
import socketserver
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HUD_FILES = {
    "hud":        os.path.join(ROOT, "web", "hud.html"),
    "emergency":  os.path.join(ROOT, "web", "hud-emergency.html"),
    "trajectory": os.path.join(ROOT, "web", "hud-trajectory.html"),
    "display":    os.path.join(ROOT, "web", "hud-driver-display.html"),
}


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve an ForeSight driver HUD.")
    ap.add_argument("--mode", choices=list(_HUD_FILES), default="hud",
                    help="which HUD to serve (default: hud)")
    ap.add_argument("--port", type=int, default=8810,
                    help="HTTP port to serve on (default 8810)")
    ap.add_argument("--ws-port", type=int, default=8804,
                    help="vehicle dash_port for live 'hud' mode (default 8804 = CAR_04)")
    ap.add_argument("--no-browser", action="store_true",
                    help="don't auto-open a browser window")
    args = ap.parse_args()

    hud_path = _HUD_FILES[args.mode]
    with open(hud_path, "rb") as fh:
        html = fh.read()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def log_message(self, *a):
            pass

    is_live = args.mode == "hud"
    url = f"http://localhost:{args.port}/?ws={args.ws_port}" if is_live else f"http://localhost:{args.port}/"
    with _Server(("localhost", args.port), Handler) as httpd:
        print("=" * 60)
        print(f"ForeSight HUD [{args.mode}]")
        print(f"  open: {url}")
        if is_live:
            print(f"  attached to vehicle on ws://localhost:{args.ws_port}")
            print("  (start the swarm first: python run_demo.py)")
        else:
            print("  standalone animated demo — no swarm needed")
        print("=" * 60)
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print(f"\n[hud:{args.mode}] stopped.")


if __name__ == "__main__":
    main()
