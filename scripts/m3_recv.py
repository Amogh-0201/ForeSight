"""M3 throwaway receiver: listen on the V2V port and print every packet.

Run this in one terminal, then run m3_send.py in another. There is NO server
here -- this is just a peer that happens to be listening. It exits after a
timeout so it never hangs a test run.

    python scripts/m3_recv.py [seconds]
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import protocol
from transport import UdpBroadcastTransport


async def main(seconds: float) -> None:
    count = 0

    def on_datagram(data: bytes, addr) -> None:
        nonlocal count
        try:
            pkt = protocol.parse(data)
        except protocol.ProtocolError as exc:
            print(f"[recv] dropped malformed packet from {addr}: {exc}")
            return
        count += 1
        tel = pkt["telemetry"]
        print(
            f"[recv] #{count} from {addr[0]}: "
            f"{pkt['device_id']} -> {protocol.packet_hazard_label(pkt)} @ "
            f"({tel['latitude']},{tel['longitude']}) "
            f"(gz {pkt['sensors']['impact_gz']}, L{pkt['system_alert_level']})"
        )

    transport = UdpBroadcastTransport(on_datagram=on_datagram)
    await transport.start()
    print(f"[recv] listening on UDP {protocol.UDP_PORT} for {seconds:.0f}s "
          f"(no server involved)...")
    try:
        await asyncio.sleep(seconds)
    finally:
        await transport.close()
        print(f"[recv] done. received {count} packet(s).")


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    asyncio.run(main(secs))
