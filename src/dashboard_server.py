"""ForeSight V2V — per-node dashboard server.

One tiny server per vehicle, on that vehicle's `dash_port`. It does two jobs on
a single port:

  * HTTP GET  -> serves the self-contained `dashboard.html` (so the operator can
    just open http://localhost:8801), and
  * WebSocket -> pushes a fresh state snapshot ~5 Hz to the browser.

This is a *display* channel only. It never influences consensus and is not part
of the V2V network -- pull the plug on it and the swarm behaves identically.
Implemented with the `websockets` library (the project's only dependency).
"""

from __future__ import annotations

import asyncio
import json
from typing import Callable, Optional

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

_FALLBACK_HTML = (
    "<!doctype html><meta charset='utf-8'><title>ForeSight</title>"
    "<body style='font-family:sans-serif'>dashboard.html not found</body>"
)


class DashboardServer:
    def __init__(
        self,
        state_provider: Callable[[], dict],
        port: int,
        html: Optional[str] = None,
        *,
        host: str = "localhost",
        interval_s: float = 0.2,  # ~5 Hz push
    ) -> None:
        self._state_provider = state_provider
        self.port = port
        self._host = host
        self._interval_s = interval_s
        self._html_bytes = (html or _FALLBACK_HTML).encode("utf-8")
        self._server = None

    async def start(self) -> None:
        self._server = await serve(
            self._handler, self._host, self.port, process_request=self._process_request
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    # -- HTTP: serve the dashboard page for any non-WebSocket request --------
    def _process_request(self, connection, request):
        upgrade = request.headers.get("Upgrade")
        if upgrade and upgrade.lower() == "websocket":
            return None  # let the WebSocket handshake proceed
        headers = Headers()
        headers["Content-Type"] = "text/html; charset=utf-8"
        headers["Content-Length"] = str(len(self._html_bytes))
        return Response(200, "OK", headers, self._html_bytes)

    # -- WebSocket: stream snapshots until the client goes away --------------
    async def _handler(self, connection) -> None:
        try:
            while True:
                await connection.send(json.dumps(self._state_provider()))
                await asyncio.sleep(self._interval_s)
        except ConnectionClosed:
            pass
