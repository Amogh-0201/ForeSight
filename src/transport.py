"""ForeSight V2V — vehicle-to-vehicle transport.

The whole architecture hinges on there being **no central process**: vehicles
talk only by shouting small datagrams onto the local network and listening for
everyone else's. This module defines that contract (`Transport`) and two
implementations:

  * `UdpBroadcastTransport` -- the real thing: an asyncio DatagramProtocol that
    binds a fixed UDP port with SO_REUSEADDR (so many vehicles can share it on
    one machine) and SO_BROADCAST, sending to a broadcast address. There is no
    server; every node is a peer. A node also hears its own broadcasts, which
    is why the consensus layer filters out its own reporter id.

  * `InMemoryBus` / `InMemoryTransport` -- an in-process stand-in used by tests
    and headless simulations. Same interface, deterministic, no sockets.

Because `VehicleNode` depends only on the `Transport` interface, swapping real
UDP for the in-memory bus (or, later, a different radio) touches nothing else.
"""

from __future__ import annotations

import asyncio
import socket
from typing import Callable, Optional

from protocol import UDP_PORT

# Callback invoked with (raw_bytes, sender_addr) for each datagram received.
DatagramHandler = Callable[[bytes, object], None]


class Transport:
    """Interface every transport implements. No central coordinator exists."""

    #: set by the owner (VehicleNode) before start(); called on each datagram.
    on_datagram: Optional[DatagramHandler] = None

    async def start(self) -> None:
        raise NotImplementedError

    async def broadcast(self, data: bytes) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Real UDP broadcast transport.
# ---------------------------------------------------------------------------
class _UdpProtocol(asyncio.DatagramProtocol):
    def __init__(self, on_datagram: Callable[[bytes, object], None]) -> None:
        self._on_datagram = on_datagram

    def datagram_received(self, data: bytes, addr: object) -> None:
        self._on_datagram(data, addr)

    def error_received(self, exc: Exception) -> None:  # pragma: no cover - rare
        # A transient ICMP error must never take a node down; just ignore it.
        pass


class UdpBroadcastTransport(Transport):
    def __init__(
        self,
        port: int = UDP_PORT,
        broadcast_addr: str = "255.255.255.255",
        on_datagram: Optional[DatagramHandler] = None,
    ) -> None:
        self.port = port
        self.broadcast_addr = broadcast_addr
        self.on_datagram = on_datagram
        self._transport: Optional[asyncio.DatagramTransport] = None

    async def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(("", self.port))  # INADDR_ANY: hear broadcasts from any peer
        sock.setblocking(False)

        loop = asyncio.get_running_loop()
        self._transport, _ = await loop.create_datagram_endpoint(
            lambda: _UdpProtocol(self._dispatch), sock=sock
        )

    def _dispatch(self, data: bytes, addr: object) -> None:
        if self.on_datagram is not None:
            self.on_datagram(data, addr)

    async def broadcast(self, data: bytes) -> None:
        if self._transport is None:
            raise RuntimeError("transport not started")
        # Fire-and-forget: broadcast is inherently best-effort, exactly like a
        # short-range radio. There is no ack and no retransmit.
        self._transport.sendto(data, (self.broadcast_addr, self.port))

    async def close(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None


# ---------------------------------------------------------------------------
# In-process bus (tests / headless simulation) -- same interface, no sockets.
# ---------------------------------------------------------------------------
class InMemoryBus:
    """A shared medium that fans a broadcast out to every attached transport.

    Mirrors real UDP broadcast semantics: the sender also receives its own
    packet (delivery is to *all* members), so consensus self-filtering is
    exercised exactly as it is over real sockets.
    """

    def __init__(self) -> None:
        self._members: list["InMemoryTransport"] = []
        self.delivered: list[bytes] = []  # spy log of everything put on the wire

    def attach(self, transport: "InMemoryTransport") -> None:
        self._members.append(transport)

    def deliver(self, data: bytes, sender: "InMemoryTransport") -> None:
        self.delivered.append(data)
        for member in self._members:
            if member.on_datagram is not None:
                member.on_datagram(data, ("mem", id(sender)))


class InMemoryTransport(Transport):
    def __init__(self, bus: InMemoryBus) -> None:
        self._bus = bus
        self.on_datagram = None
        bus.attach(self)

    async def start(self) -> None:
        pass

    async def broadcast(self, data: bytes) -> None:
        self._bus.deliver(data, self)

    async def close(self) -> None:
        pass
