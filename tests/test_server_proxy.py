"""Proxy handler and message queue against a real upstream WebSocket server."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from starlette.websockets import WebSocketDisconnect

from src.open_llm_vtuber.proxy_handler import ProxyHandler
from src.open_llm_vtuber.proxy_message_queue import ProxyMessageQueue

real_sleep = asyncio.sleep


async def until(predicate, timeout: float = 3.0) -> None:
    deadline = asyncio.get_event_loop().time() + timeout
    while not predicate():
        assert asyncio.get_event_loop().time() < deadline, "condition not met"
        await real_sleep(0.01)


class Upstream:
    """The server behind the proxy: records input and can push frames."""

    def __init__(self) -> None:
        self.received: list[dict] = []
        self.sockets: list[web.WebSocketResponse] = []

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        self.sockets.append(socket)
        async for message in socket:
            self.received.append(json.loads(message.data))
        return socket

    def types(self) -> list[str]:
        return [m["type"] for m in self.received]


class Client:
    """A proxy client that behaves like a FastAPI WebSocket."""

    def __init__(self, fail_send: bool = False) -> None:
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self.closed_with = None
        self.fail_send = fail_send

    async def accept(self) -> None:
        return None

    async def receive_json(self):
        item = await self.inbox.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def send_json(self, message: dict) -> None:
        if self.fail_send:
            raise RuntimeError("gone")
        self.sent.append(message)

    async def close(self, code: int = 1000) -> None:
        self.closed_with = code


@asynccontextmanager
async def proxy_stack():
    upstream = Upstream()
    app = web.Application()
    app.router.add_get("/ws", upstream.handle)
    server = TestServer(app)
    await server.start_server()
    handler = ProxyHandler(str(server.make_url("/ws")))
    try:
        yield upstream, handler
    finally:
        await handler.disconnect()
        await server.close()


@pytest.mark.asyncio
async def test_messages_are_relayed_both_ways() -> None:
    async with proxy_stack() as (upstream, proxy):
        first, second = Client(), Client()
        tasks = [
            asyncio.create_task(proxy.handle_client_connection(client))
            for client in (first, second)
        ]
        await until(lambda: upstream.types().count("request-init-config") == 2)

        # Malformed frames are dropped; ordinary ones are forwarded.
        first.inbox.put_nowait(["not", "an", "object"])
        first.inbox.put_nowait({"type": "fetch-configs"})
        await until(lambda: "fetch-configs" in upstream.types())

        first.inbox.put_nowait({"type": "text-input", "text": "one"})
        await until(lambda: "text-input" in upstream.types())
        assert "user-input-transcription" in upstream.types()
        assert second.sent[-1] == {"type": "user-input-transcription", "text": "one"}
        assert first.sent == []

        # A second message waits until the running conversation ends.
        first.inbox.put_nowait({"type": "text-input", "text": "two"})
        await asyncio.sleep(0.3)
        assert upstream.types().count("text-input") == 1
        socket = upstream.sockets[0]
        await socket.send_str("")
        await socket.send_str("{}")
        await socket.send_str("not json")
        await socket.send_str("[1]")
        await socket.send_json({"type": "control", "text": "conversation-chain-end"})
        await until(lambda: upstream.types().count("text-input") == 2)

        second.inbox.put_nowait({"type": "interrupt-signal"})
        await until(lambda: "interrupt-signal" in upstream.types())
        assert proxy.message_queue.conversation_active is False

        audio = {"type": "audio", "audio": "A" * 100, "volumes": [0.1] * 20}
        await socket.send_json(audio)
        await until(lambda: audio in first.sent and audio in second.sent)

        first.inbox.put_nowait(WebSocketDisconnect())
        second.inbox.put_nowait(RuntimeError("broken pipe"))
        await asyncio.gather(*tasks)

        assert proxy.clients == {}
        assert proxy.connected is False
        assert proxy._session is None


@pytest.mark.asyncio
async def test_unreachable_server_rejects_the_client() -> None:
    proxy = ProxyHandler("ws://127.0.0.1:1/ws")
    client = Client()

    await proxy.handle_client_connection(client)

    assert client.closed_with == 1011
    assert proxy.clients == {}
    assert proxy._session is None


@pytest.mark.asyncio
async def test_lost_server_is_reconnected(monkeypatch) -> None:
    async def fast_sleep(delay, *args):
        await real_sleep(min(delay, 0.02), *args)

    async with proxy_stack() as (upstream, proxy):
        monkeypatch.setattr(asyncio, "sleep", fast_sleep)
        await proxy.connect_to_server()
        await proxy.connect_to_server()  # already connected
        assert len(upstream.sockets) == 1

        late = Client()
        late.inbox.put_nowait({"type": "from-late-client"})
        task = asyncio.create_task(proxy.handle_client_connection(late))
        await until(lambda: "from-late-client" in upstream.types())
        task.cancel()
        proxy.clients.clear()

        await upstream.sockets[0].close()
        await until(lambda: len(upstream.sockets) == 2)

        proxy.connected = False
        await proxy.forward_to_server({"type": "after-reconnect"})
        await until(lambda: "after-reconnect" in upstream.types())


@pytest.mark.asyncio
async def test_failed_reconnect_and_heartbeat_errors_are_retried(monkeypatch) -> None:
    async def fast_sleep(delay, *args):
        await real_sleep(min(delay, 0.01), *args)

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    proxy = ProxyHandler("ws://127.0.0.1:1/ws")
    attempts = []

    class BrokenSocket:
        closed = False

        async def send_json(self, message):
            attempts.append("heartbeat")
            raise ConnectionResetError("reset")

        async def close(self):
            return None

    proxy.connected, proxy.server_ws = True, BrokenSocket()
    task = asyncio.create_task(proxy._maintain_connection())
    await until(lambda: attempts == ["heartbeat"] and not proxy.connected)
    await until(lambda: proxy._session is None)
    proxy._running = False
    await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_initialisation_failure_keeps_the_client(monkeypatch) -> None:
    proxy = ProxyHandler("ws://unused")

    async def connect():
        proxy.connected = True

    async def forward(message, sender_id=None):
        raise ConnectionResetError("reset")

    monkeypatch.setattr(proxy, "connect_to_server", connect)
    monkeypatch.setattr(proxy, "forward_to_server", forward)
    client = Client()
    client.inbox.put_nowait(WebSocketDisconnect())

    await proxy.handle_client_connection(client)

    assert proxy.clients == {}


@pytest.mark.asyncio
async def test_connect_that_does_not_connect_skips_initialisation(
    monkeypatch,
) -> None:
    proxy = ProxyHandler("ws://unused")

    async def connect():
        return None

    monkeypatch.setattr(proxy, "connect_to_server", connect)
    client = Client()
    client.inbox.put_nowait(WebSocketDisconnect())

    await proxy.handle_client_connection(client)
    await proxy.forward_to_server({"type": "dropped"})

    assert proxy.clients == {}


@pytest.mark.asyncio
async def test_broadcast_excludes_and_removes_broken_clients() -> None:
    proxy = ProxyHandler()
    good, excluded, broken = Client(), Client(), Client(fail_send=True)
    proxy.clients = {"good": good, "excluded": excluded, "broken": broken}

    await proxy.broadcast_to_clients({})
    await proxy.broadcast_to_clients({"type": "x"}, exclude_client="excluded")

    assert good.sent == [{"type": "x"}]
    assert excluded.sent == []
    assert set(proxy.clients) == {"good", "excluded"}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["ERROR", "CLOSED", "BINARY", "raise"])
async def test_server_reader_stops_cleanly(kind, monkeypatch) -> None:
    import aiohttp

    proxy = ProxyHandler()

    class Socket:
        closed = False

        def exception(self):
            return RuntimeError("socket error")

        async def receive(self):
            self.closed = kind in ("BINARY", "raise")
            if kind == "raise":
                raise RuntimeError("receive failed")
            return aiohttp.WSMessage(getattr(aiohttp.WSMsgType, kind), b"", None)

    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))
    proxy.connected, proxy.server_ws = True, Socket()
    proxy.message_queue._conversation_active = True

    await proxy.forward_server_messages()

    assert proxy.connected is False
    assert proxy.message_queue.conversation_active is False


@pytest.mark.asyncio
async def test_server_reader_survives_a_broken_connection_object() -> None:
    proxy = ProxyHandler()

    class Socket:
        @property
        def closed(self):
            raise RuntimeError("detached")

    proxy.connected, proxy.server_ws = True, Socket()
    await proxy.forward_server_messages()
    assert proxy.connected is False


@pytest.mark.asyncio
async def test_queue_without_forwarder_keeps_messages() -> None:
    queue = ProxyMessageQueue()
    queue.queue_message({"type": "text-input", "text": "waiting"})

    assert queue.has_pending_messages() and queue._consumer_task is None
    await queue._forward_message({"type": "text-input"})
    queue.stop()
    queue.clear()
    assert not queue.has_pending_messages()


@pytest.mark.asyncio
async def test_queue_drains_in_order_then_pauses() -> None:
    queue = ProxyMessageQueue()
    forwarded = []

    async def forward(message, sender_id):
        forwarded.append((message["type"], sender_id))

    queue.initialize(forward)
    queue.queue_message({"type": "text-input", "text": "a"}, "c1")
    queue.queue_message({"type": "ai-speak-signal"}, "c2")
    await until(lambda: len(forwarded) == 2)
    assert forwarded == [("user-input-transcription", "c1"), ("text-input", "c1")]

    queue.conversation_active = False
    queue.conversation_active = False
    await until(lambda: len(forwarded) == 3)
    assert forwarded[-1] == ("ai-speak-signal", "c2")

    queue.conversation_active = False
    await until(lambda: queue._consumer_task.done())
    assert queue._running is False


@pytest.mark.asyncio
async def test_queue_recovers_from_forwarding_and_consumer_errors() -> None:
    queue = ProxyMessageQueue()

    async def forward(message, sender_id):
        raise RuntimeError("upstream down")

    queue.initialize(forward)
    queue.queue_message({"type": "other"})
    await until(lambda: not queue.has_pending_messages())
    await until(lambda: queue.conversation_active is False)
    queue.stop()
    await real_sleep(0)  # let the cancelled consumer unwind

    queue._consumer_task = None
    queue.message_queue.append({"broken": True})
    queue._ensure_consumer_running()
    await until(lambda: queue._consumer_task.done())
    assert queue._running is False


@pytest.mark.asyncio
async def test_reconnect_failures_are_retried(monkeypatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0.01))
    proxy = ProxyHandler("ws://unused")
    attempts = []

    async def refuse():
        attempts.append(1)
        raise ConnectionRefusedError("down")

    monkeypatch.setattr(proxy, "connect_to_server", refuse)
    task = asyncio.create_task(proxy._maintain_connection())
    await until(lambda: len(attempts) >= 2)
    proxy._running = False
    await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_session_creation_failure_is_reported(monkeypatch) -> None:
    import aiohttp

    def broken_session():
        raise RuntimeError("no session")

    monkeypatch.setattr(aiohttp, "ClientSession", broken_session)
    proxy = ProxyHandler()

    with pytest.raises(RuntimeError, match="no session"):
        await proxy.connect_to_server()
    assert proxy.connected is False


@pytest.mark.asyncio
async def test_message_arriving_while_idle_is_still_delivered() -> None:
    queue = ProxyMessageQueue()
    forwarded = []

    async def forward(message, sender_id):
        forwarded.append(message["type"])
        queue.conversation_active = False

    queue.initialize(forward)
    queue.queue_message({"type": "first"})
    await until(lambda: forwarded == ["first"])
    await asyncio.sleep(0.3)  # the consumer is in its idle wait
    queue.queue_message({"type": "second"})
    await until(lambda: forwarded == ["first", "second"])
    queue.stop()


@pytest.mark.asyncio
async def test_consumer_exits_when_asked_to_stop() -> None:
    queue = ProxyMessageQueue()
    queue.initialize(lambda message, sender_id: None)
    queue.conversation_active = True
    queue.queue_message({"type": "held"})
    await real_sleep(0.15)

    queue._running = False
    await asyncio.wait_for(queue._consumer_task, 2)

    assert queue.has_pending_messages()
