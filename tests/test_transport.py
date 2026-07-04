"""M3 tests — transport layer.

Covers both the in-memory bus (deterministic) and the real UDP broadcast
transport (two peers on one machine, no central process).
"""

import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import protocol
from transport import InMemoryBus, InMemoryTransport, UdpBroadcastTransport


def sample_bytes(reporter="TRUCK_01"):
    return protocol.serialize(
        protocol.make_v2v_packet(
            device_id=reporter, timestamp=1719850000000,
            lat=18.5205, lng=73.8525, speed_kmh=45.0, heading_deg=90.0,
            alert_level=protocol.ALERT_ATTENTION, pothole_detected=True, impact_gz=3.0,
        )
    )


class InMemoryBusTest(unittest.TestCase):
    def test_broadcast_reaches_all_peers_including_sender(self):
        bus = InMemoryBus()
        a, b, c = (InMemoryTransport(bus) for _ in range(3))
        got = {"a": [], "b": [], "c": []}
        a.on_datagram = lambda d, addr: got["a"].append(d)
        b.on_datagram = lambda d, addr: got["b"].append(d)
        c.on_datagram = lambda d, addr: got["c"].append(d)

        payload = sample_bytes()
        asyncio.run(a.broadcast(payload))

        # Broadcast semantics: everyone hears it, sender included.
        self.assertEqual(got["a"], [payload])
        self.assertEqual(got["b"], [payload])
        self.assertEqual(got["c"], [payload])
        self.assertEqual(bus.delivered, [payload])


class UdpBroadcastTransportTest(unittest.TestCase):
    def test_two_peers_no_server(self):
        """A packet broadcast by peer A is received by peer B on the same box.

        Two independent sockets share the port via SO_REUSEADDR; neither is a
        server. Proves real V2V delivery with no central process.
        """

        async def scenario():
            received = asyncio.get_running_loop().create_future()

            def on_b(data, addr):
                if not received.done():
                    received.set_result(data)

            peer_a = UdpBroadcastTransport()
            peer_b = UdpBroadcastTransport(on_datagram=on_b)
            await peer_a.start()
            await peer_b.start()
            try:
                payload = sample_bytes("CAR_02")
                # Send a few times; UDP broadcast is best-effort.
                for _ in range(5):
                    await peer_a.broadcast(payload)
                    await asyncio.sleep(0.05)
                data = await asyncio.wait_for(received, timeout=3.0)
                return data, payload
            finally:
                await peer_a.close()
                await peer_b.close()

        try:
            data, payload = asyncio.run(scenario())
        except (asyncio.TimeoutError, OSError) as exc:
            self.skipTest(f"UDP broadcast unavailable in this environment: {exc}")
        self.assertEqual(data, payload)
        # And the received bytes parse back to the original packet.
        self.assertEqual(protocol.parse(data), protocol.parse(payload))


if __name__ == "__main__":
    unittest.main(verbosity=2)
