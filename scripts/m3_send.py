"""M3 throwaway sender: broadcast a few unified V2V packets and exit.

Run m3_recv.py first (in another terminal), then this. No connection is
established and no server is contacted -- packets are simply broadcast onto the
local network for any listening peer.

    python scripts/m3_send.py [count]
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import protocol
from transport import UdpBroadcastTransport


async def main(count: int) -> None:
    transport = UdpBroadcastTransport()
    await transport.start()
    try:
        for i in range(count):
            pkt = protocol.make_v2v_packet(
                device_id="TEST_SENDER",
                timestamp=int(time.time() * 1000),
                lat=18.52051,
                lng=73.85249,
                speed_kmh=45.0,
                heading_deg=45.0,
                alert_level=protocol.ALERT_ATTENTION,
                pothole_detected=True,
                impact_gz=3.1,
            )
            raw = protocol.serialize(pkt)
            await transport.broadcast(raw)
            tel = pkt["telemetry"]
            print(f"[send] broadcast #{i + 1}: pothole @ "
                  f"({tel['latitude']},{tel['longitude']}) ({len(raw)} bytes)")
            await asyncio.sleep(0.2)
    finally:
        await transport.close()
        print("[send] done.")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    asyncio.run(main(n))
