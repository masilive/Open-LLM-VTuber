"""Live chat bridges against loopback stand-ins for the proxy and platform APIs."""

import asyncio
import base64
import json
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from src.open_llm_vtuber.live import kick_live, proxy_platform, youtube_live
from src.open_llm_vtuber.live.live_interface import MessageQueue
from src.open_llm_vtuber.live.proxy_platform import (
    ProxyLivePlatform,
    build_proxy_url,
)
from tests.test_engines_helpers import Recorder, fake_module, load


async def _until(condition, timeout: float = 5.0) -> None:
    for _ in range(int(timeout / 0.005)):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not met in time")


class FakeProxy:
    """The server side of /proxy-ws."""

    def __init__(self) -> None:
        self.received: list[dict] = []
        self.sockets: list[web.WebSocketResponse] = []
        app = web.Application()
        app.router.add_get("/proxy-ws", self._handle)
        self.server = TestServer(app, host="127.0.0.1")

    async def _handle(self, request):
        socket = web.WebSocketResponse(max_msg_size=0)
        await socket.prepare(request)
        self.sockets.append(socket)
        async for message in socket:
            self.received.append(json.loads(message.data))
        return socket

    @property
    def url(self) -> str:
        return str(self.server.make_url("/proxy-ws")).replace("http", "ws", 1)

    @property
    def texts(self) -> list[str]:
        return [message["text"] for message in self.received]


@pytest.fixture
async def proxy():
    fake = FakeProxy()
    await fake.server.start_server()
    yield fake
    for socket in fake.sockets:
        await socket.close()
    await fake.server.close()


@pytest.fixture(autouse=True)
def _fast_reconnect(monkeypatch):
    monkeypatch.setattr(proxy_platform, "RECONNECT_INITIAL_DELAY", 0.01)
    monkeypatch.setattr(proxy_platform, "RECONNECT_MAX_DELAY", 0.02)


class Bridge(ProxyLivePlatform):
    async def run(self):
        raise AssertionError("not used")


# --- Proxy plumbing ----------------------------------------------------------


@pytest.mark.parametrize(
    "host, expected",
    [
        ("localhost", "ws://localhost:8000/proxy-ws"),
        ("0.0.0.0", "ws://localhost:8000/proxy-ws"),
        ("::", "ws://localhost:8000/proxy-ws"),
        ("", "ws://localhost:8000/proxy-ws"),
        ("::1", "ws://[::1]:8000/proxy-ws"),
        ("[::1]", "ws://[::1]:8000/proxy-ws"),
        ("192.168.1.2", "ws://192.168.1.2:8000/proxy-ws"),
    ],
)
def test_proxy_url_is_derived_from_the_server_address(host, expected):
    assert build_proxy_url(host, 8000) == expected


async def test_message_queue_is_first_in_first_out():
    queue = MessageQueue()
    assert queue.empty()

    await queue.put("a")
    await queue.put("b")

    assert queue.qsize() == 2
    assert [await queue.get(), await queue.get()] == ["a", "b"]


async def test_messages_are_sent_as_text_input(proxy):
    bridge = Bridge(proxy.url)

    assert await bridge.connect()
    assert bridge.is_connected
    assert await bridge.send_message("hi")
    await _until(lambda: proxy.received)
    await bridge.disconnect()

    assert proxy.received == [{"type": "text-input", "text": "hi"}]
    assert not bridge.is_connected
    assert not await bridge.send_message("late")
    await bridge.disconnect()


async def test_unreachable_proxy_is_reported():
    bridge = Bridge("ws://127.0.0.1:1/proxy-ws")

    assert not await bridge.connect()
    await bridge.start_receiving()
    await bridge.disconnect()


async def test_a_failed_send_marks_the_connection_lost(proxy, monkeypatch):
    bridge = Bridge(proxy.url)
    await bridge.connect()

    async def broken(data):
        raise ConnectionResetError("gone")

    monkeypatch.setattr(bridge._websocket, "send_str", broken)

    assert not await bridge.send_message("hi")
    assert not bridge.is_connected
    await bridge.disconnect()


async def test_replies_reach_handlers_even_when_large_or_odd(proxy):
    bridge = Bridge(proxy.url)
    received = []

    def broken(message):
        raise RuntimeError("handler bug")

    await bridge.register_message_handler(broken)
    await bridge.register_message_handler(received.append)
    await bridge.connect()
    receiver = asyncio.create_task(bridge.start_receiving())
    await _until(lambda: proxy.sockets)

    socket = proxy.sockets[0]
    await socket.send_bytes(b"binary frames are ignored")
    await socket.send_str("{not json")
    await socket.send_json({"type": "audio", "audio": "A" * 5_000_000})
    await _until(lambda: received)
    # Not running, so a closed connection ends the receiver.
    await socket.close()
    await asyncio.wait_for(receiver, 5)

    assert len(received[0]["audio"]) == 5_000_000
    assert not bridge.is_connected
    await bridge.disconnect()


async def test_receiver_reconnects_while_running(proxy):
    bridge = Bridge(proxy.url)
    bridge._running = True
    await bridge.connect()
    receiver = asyncio.create_task(bridge.start_receiving())
    await _until(lambda: len(proxy.sockets) == 1)

    await proxy.sockets[0].close()
    await _until(lambda: len(proxy.sockets) == 2 and bridge.is_connected)
    assert await bridge.send_message("again")
    await _until(lambda: proxy.texts == ["again"])

    await bridge.disconnect()
    await asyncio.wait_for(receiver, 5)


async def test_reconnect_backs_off_until_stopped(monkeypatch):
    bridge = Bridge("ws://127.0.0.1:1/proxy-ws")
    bridge._running = True
    delays = []

    async def connect(proxy_url=None):
        return False

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == 3:
            bridge._running = False

    monkeypatch.setattr(bridge, "connect", connect)
    monkeypatch.setattr(
        proxy_platform, "asyncio", SimpleNamespace(sleep=sleep, to_thread=None)
    )

    assert not await bridge._reconnect()
    assert delays == [0.01, 0.02, 0.02]


async def test_reconnect_closes_the_old_socket_and_honours_a_stop(monkeypatch):
    bridge = Bridge()
    bridge._running = True
    closed = []

    async def close():
        closed.append("socket")

    bridge._websocket = SimpleNamespace(closed=False, close=close)

    async def connect(proxy_url=None):
        bridge._running = False  # stopped while the connection was being made
        bridge._websocket = None
        return True

    monkeypatch.setattr(bridge, "connect", connect)

    assert not await bridge._reconnect()
    assert closed == ["socket"]


class _FrameSocket:
    closed = False

    def __init__(self, frames=(), error=None):
        self.frames = list(frames)
        self.error = error

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.frames:
            return self.frames.pop(0)
        if self.error:
            raise self.error
        raise StopAsyncIteration


@pytest.mark.parametrize("kind", [aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR])
async def test_receive_stops_on_closing_frames(kind):
    bridge = Bridge()
    after = SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data="{}")
    bridge._websocket = _FrameSocket([SimpleNamespace(type=kind), after])
    bridge._connected = True

    await bridge.start_receiving()

    assert bridge._websocket.frames == [after]
    assert not bridge.is_connected


async def test_receive_errors_end_the_connection():
    bridge = Bridge()
    bridge._websocket = _FrameSocket(error=ConnectionResetError("gone"))
    bridge._connected = True

    await bridge.start_receiving()

    assert not bridge.is_connected


async def test_receive_can_be_cancelled(proxy):
    bridge = Bridge(proxy.url)
    bridge._running = True
    await bridge.connect()
    receiver = asyncio.create_task(bridge.start_receiving())
    await asyncio.sleep(0.02)

    receiver.cancel()
    with pytest.raises(asyncio.CancelledError):
        await receiver
    await bridge.disconnect()


# --- BiliBili ----------------------------------------------------------------


class _BLiveClient:
    instances: list["_BLiveClient"] = []
    stop_error: Exception | None = None

    def __init__(self, room_id, session):
        self.room_id = room_id
        self.session = session
        self.stops = 0
        self.stopped = asyncio.Event()
        _BLiveClient.instances.append(self)

    def set_handler(self, handler):
        self.handler = handler

    def start(self):
        self.started = True

    async def join(self):
        await self.stopped.wait()

    async def stop_and_close(self):
        self.stops += 1
        self.stopped.set()
        if self.stop_error:
            raise self.stop_error


@pytest.fixture
def bilibili(monkeypatch):
    class BaseHandler:
        pass

    web_models = fake_module("blivedm.models.web", DanmakuMessage=object)
    models = fake_module("blivedm.models", web=web_models)
    handlers = fake_module("blivedm.handlers", BaseHandler=BaseHandler)
    blivedm = fake_module(
        "blivedm", BLiveClient=_BLiveClient, models=models, handlers=handlers
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(_BLiveClient, "instances", [])
    monkeypatch.setattr(_BLiveClient, "stop_error", None)
    return load(
        monkeypatch,
        "live.bilibili_live",
        {
            "blivedm": blivedm,
            "blivedm.models": models,
            "blivedm.models.web": web_models,
            "blivedm.handlers": handlers,
        },
    )


def test_bilibili_without_blivedm_explains_how_to_install(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    module = load(monkeypatch, "live.bilibili_live", {"blivedm": None})

    assert module.BLIVEDM_AVAILABLE is False
    with pytest.raises(ImportError, match="git\\+https://github.com/xfgryujk"):
        module.BiliBiliLivePlatform([1])


def test_bilibili_requires_a_room(bilibili):
    with pytest.raises(ValueError, match="room ID"):
        bilibili.BiliBiliLivePlatform([])


async def test_bilibili_does_not_send_to_the_live_room(bilibili):
    platform = bilibili.BiliBiliLivePlatform([1])

    assert not await platform.send_message("x")


async def test_bilibili_forwards_danmaku_until_stopped(bilibili, proxy):
    platform = bilibili.BiliBiliLivePlatform(
        [42], sessdata="cookie-value", proxy_url=proxy.url
    )
    runner = asyncio.create_task(platform.run())
    await _until(lambda: _BLiveClient.instances and platform.is_connected)
    client = _BLiveClient.instances[0]
    cookies = {cookie.key: cookie.value for cookie in client.session.cookie_jar}

    client.handler._on_heartbeat(client, SimpleNamespace(popularity=3))
    client.handler._on_danmaku(client, SimpleNamespace(uname="u", msg="hello"))
    await _until(lambda: proxy.texts == ["hello"])
    client.stopped.set()
    await asyncio.wait_for(runner, 5)

    assert (client.room_id, client.started) == (42, True)
    assert cookies == {"SESSDATA": "cookie-value"}
    assert client.stops == 1
    assert client.session.closed
    assert not platform.is_connected
    assert not platform._forward_tasks


async def test_bilibili_disconnect_survives_a_client_that_fails_to_stop(
    bilibili, proxy
):
    _BLiveClient.stop_error = RuntimeError("stuck")
    platform = bilibili.BiliBiliLivePlatform([1], proxy_url=proxy.url)
    runner = asyncio.create_task(platform.run())
    await _until(lambda: _BLiveClient.instances)

    await platform.disconnect()
    await asyncio.wait_for(runner, 5)

    assert _BLiveClient.instances[0].stops == 1


async def test_bilibili_stops_when_the_proxy_is_unreachable(bilibili):
    platform = bilibili.BiliBiliLivePlatform([1], proxy_url="ws://127.0.0.1:1/x")

    await asyncio.wait_for(platform.run(), 10)

    assert _BLiveClient.instances == []


async def test_bilibili_cleans_up_when_the_client_fails(bilibili, proxy, monkeypatch):
    async def join(self):
        raise RuntimeError("room closed")

    monkeypatch.setattr(_BLiveClient, "join", join)
    platform = bilibili.BiliBiliLivePlatform([1], proxy_url=proxy.url)

    await asyncio.wait_for(platform.run(), 5)

    assert _BLiveClient.instances[0].stops == 1
    assert not platform.is_connected


# --- YouTube -----------------------------------------------------------------


def _item(message_id, text, author="Ann"):
    return {
        "id": message_id,
        "snippet": {"displayMessage": text},
        "authorDetails": {"displayName": author},
    }


class FakeYouTube:
    def __init__(self) -> None:
        self.requests = []
        self.pages: list = []
        self.live_chat_id = "chat"
        app = web.Application()
        app.router.add_get("/videos", self._videos)
        app.router.add_get("/liveChatMessages", self._messages)
        self.server = TestServer(app, host="127.0.0.1")

    async def _videos(self, request):
        self.requests.append(request)
        items = (
            [{"liveStreamingDetails": {"activeLiveChatId": self.live_chat_id}}]
            if self.live_chat_id
            else []
        )
        return web.json_response({"items": items})

    async def _messages(self, request):
        self.requests.append(request)
        page = self.pages.pop(0) if self.pages else {"items": []}
        if page == "error":
            return web.Response(status=403, text="quota")
        return web.json_response(page)


@pytest.fixture
async def youtube(monkeypatch):
    fake = FakeYouTube()
    await fake.server.start_server()
    monkeypatch.setattr(
        youtube_live, "YOUTUBE_API_BASE_URL", str(fake.server.make_url("")).rstrip("/")
    )
    yield fake
    await fake.server.close()


def _youtube_platform(**kwargs):
    return youtube_live.YouTubeLivePlatform(["video"], "secret-key", **kwargs)


@pytest.mark.parametrize("video_ids, api_key", [([], "k"), (["v"], "")])
def test_youtube_requires_videos_and_a_key(video_ids, api_key):
    with pytest.raises(ValueError):
        youtube_live.YouTubeLivePlatform(video_ids, api_key)


async def test_youtube_sends_the_key_in_a_header_only(youtube):
    platform = _youtube_platform()

    assert await platform._resolve_live_chat_id("video") == "chat"
    youtube.live_chat_id = None
    assert await platform._resolve_live_chat_id("video") is None
    await platform.disconnect()

    request = youtube.requests[0]
    assert request.headers["X-goog-api-key"] == "secret-key"
    assert "secret-key" not in str(request.url)
    assert request.query["id"] == "video"


async def test_youtube_api_errors_do_not_leak_the_key(youtube):
    youtube.pages = ["error"]
    platform = _youtube_platform()

    with pytest.raises(RuntimeError, match="YouTube API 403: quota") as error:
        await platform._get_json("liveChatMessages", {})
    await platform.disconnect()

    assert "secret-key" not in str(error.value)


def _controlled_sleep(monkeypatch, platform, stop_after: int):
    delays: list[float] = []

    async def sleep(delay):
        delays.append(delay)
        if len(delays) >= stop_after:
            platform._running = False

    monkeypatch.setattr(
        youtube_live,
        "asyncio",
        SimpleNamespace(sleep=sleep, CancelledError=asyncio.CancelledError),
    )
    return delays


def _capture_sends(platform, monkeypatch) -> list[str]:
    sent: list[str] = []

    async def send(text):
        sent.append(text)
        return True

    monkeypatch.setattr(platform, "_send_to_proxy", send)
    return sent


@pytest.mark.parametrize("include_author", [True, False])
async def test_youtube_skips_history_then_forwards_new_messages(
    youtube, monkeypatch, include_author
):
    youtube.pages = [
        {"items": [_item("1", "old")], "nextPageToken": "p2"},
        {"items": [_item("1", "old"), _item("2", "new")]},
        {"items": [], "pollingIntervalMillis": 9000},
    ]
    platform = _youtube_platform(include_author=include_author)
    platform._running = True
    sent = _capture_sends(platform, monkeypatch)
    delays = _controlled_sleep(monkeypatch, platform, stop_after=3)

    await platform._poll_chat("chat")

    assert sent == (["Ann: new"] if include_author else ["new"])
    assert delays == [5.0, 5.0, 9.0]
    assert [r.query.get("pageToken") for r in youtube.requests] == [None, "p2", "p2"]

    # A restart of the same chat forwards what arrived while it was down.
    youtube.pages = [{"items": [_item("2", "new"), _item("3", "missed")]}]
    platform._running = True
    _controlled_sleep(monkeypatch, platform, stop_after=1)
    await platform._poll_chat("chat")
    await platform.disconnect()

    assert sent[-1].endswith("missed")
    assert len(sent) == 2


def test_youtube_ignores_messages_without_text():
    payload = {"items": [_item("1", "  "), _item("2", "hi")]}

    assert [m["id"] for m in youtube_live.extract_chat_messages(payload)] == ["2"]
    assert youtube_live.extract_live_chat_id({}) is None


def test_youtube_remembers_a_bounded_number_of_ids():
    platform = _youtube_platform()
    platform._seen_order = youtube_live.deque(maxlen=2)

    assert [platform._remember_message(i) for i in ("a", "a", "b", "c", "a")] == [
        True,
        False,
        True,
        True,
        True,
    ]
    assert platform._seen_message_ids == {"c", "a"}
    assert platform._remember_message("") and platform._remember_message("")


async def test_youtube_backoff_grows_and_resets_after_success(youtube, monkeypatch):
    youtube.pages = ["error", "error", {"items": []}, "error"]
    platform = _youtube_platform()
    platform._running = True
    delays = _controlled_sleep(monkeypatch, platform, stop_after=4)

    await platform._poll_video_loop("video")
    await platform.disconnect()

    # two failures, one successful poll (its interval), then a failure again
    assert delays == [5.0, 10.0, 5.0, 5.0]


async def test_youtube_backoff_is_capped(youtube, monkeypatch):
    youtube.pages = ["error"] * 8
    platform = _youtube_platform()
    platform._running = True
    delays = _controlled_sleep(monkeypatch, platform, stop_after=7)

    await platform._poll_video_loop("video")
    await platform.disconnect()

    assert delays == [5.0, 10.0, 20.0, 40.0, 80.0, 120.0, 120.0]


async def test_youtube_waits_for_the_stream_to_go_live(youtube, monkeypatch):
    youtube.live_chat_id = None
    platform = _youtube_platform()
    platform._running = True
    delays = _controlled_sleep(monkeypatch, platform, stop_after=2)

    await platform._poll_video_loop("video")
    await platform.disconnect()

    assert delays == [30, 30]


async def test_youtube_poll_loop_propagates_cancellation(monkeypatch):
    platform = _youtube_platform()
    platform._running = True

    async def cancelled(video_id):
        raise asyncio.CancelledError

    monkeypatch.setattr(platform, "_resolve_live_chat_id", cancelled)

    with pytest.raises(asyncio.CancelledError):
        await platform._poll_video_loop("video")


async def test_youtube_run_polls_until_cancelled(youtube, proxy):
    youtube.pages = [{"items": []}, {"items": [_item("2", "hi")]}]
    platform = _youtube_platform(poll_interval_seconds=0, proxy_url=proxy.url)
    runner = asyncio.create_task(platform.run())

    await _until(lambda: proxy.texts == ["Ann: hi"])
    runner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await runner

    assert not platform.is_connected
    assert platform._session is None


async def test_youtube_run_ends_when_a_task_finishes(proxy, monkeypatch):
    platform = _youtube_platform(proxy_url=proxy.url)

    async def finish(video_id):
        return None

    monkeypatch.setattr(platform, "_poll_video_loop", finish)

    await asyncio.wait_for(platform.run(), 5)

    assert not platform.is_connected


async def test_youtube_run_stops_without_a_proxy():
    platform = _youtube_platform(proxy_url="ws://127.0.0.1:1/x")

    await asyncio.wait_for(platform.run(), 10)

    assert platform._session is None


# --- Kick --------------------------------------------------------------------


@pytest.fixture(scope="module")
def keys():
    def make():
        private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        public = private.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return private, public.decode()

    return make(), make()


def _now(offset_seconds: float = 0) -> str:
    moment = datetime.now(timezone.utc) + timedelta(seconds=offset_seconds)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _signed(private, payload, message_id="evt-1", timestamp=None, raw=None):
    body = raw if raw is not None else json.dumps(payload).encode()
    timestamp = timestamp or _now()
    signature = private.sign(
        f"{message_id}.{timestamp}.".encode() + body,
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    headers = {
        "Kick-Event-Type": "chat.message.sent",
        "Kick-Event-Message-Id": message_id,
        "Kick-Event-Message-Timestamp": timestamp,
        "Kick-Event-Signature": base64.b64encode(signature).decode(),
    }
    return {"data": body, "headers": headers}


def _chat(message_id="m1", text="hello"):
    return {"message_id": message_id, "content": text, "sender": {"username": "Bo"}}


def _kick_platform(**kwargs):
    return kick_live.KickLivePlatform(["chan"], "id", "secret", **kwargs)


@pytest.mark.parametrize(
    "slugs, client_id, secret",
    [([], "i", "s"), (["c"], "", "s"), (["c"], "i", "")],
)
def test_kick_requires_channels_and_credentials(slugs, client_id, secret):
    with pytest.raises(ValueError):
        kick_live.KickLivePlatform(slugs, client_id, secret)


@pytest.mark.parametrize(
    "timestamp, fresh",
    [
        (lambda: _now(), True),
        (lambda: _now()[:-1] + ".123456789Z", True),
        (lambda: _now()[:-1] + "+00:00", True),
        (lambda: _now(-3600), False),
        (lambda: _now(3600), False),
        (lambda: _now()[:-1], False),
        (lambda: "yesterday", False),
        (lambda: "", False),
    ],
    ids=["now", "nanoseconds", "offset", "old", "future", "naive", "text", "empty"],
)
def test_kick_timestamp_freshness(timestamp, fresh):
    assert kick_live.is_fresh_timestamp(timestamp()) is fresh


@pytest.fixture
async def webhook(keys, monkeypatch):
    """A Kick platform behind a test client, with the proxy send captured."""
    platform = _kick_platform()
    platform._public_key_pem = keys[0][1]
    state = SimpleNamespace(
        platform=platform, sent=[], deliver=True, current_key=keys[0][1], fetches=0
    )

    async def send(text):
        if state.deliver:
            state.sent.append(text)
        return state.deliver

    async def fetch():
        state.fetches += 1
        if state.current_key is None:
            raise RuntimeError("Kick API 500")
        return state.current_key

    monkeypatch.setattr(platform, "_send_to_proxy", send)
    monkeypatch.setattr(platform, "_fetch_public_key", fetch)
    app = web.Application()
    app.router.add_post("/kick", platform._handle_webhook)
    async with TestClient(TestServer(app, host="127.0.0.1")) as client:

        async def post(**request):
            response = await client.post("/kick", **request)
            return response.status, await response.text()

        state.post = post
        yield state


async def test_kick_delivers_a_signed_message_once(webhook, keys):
    request = _signed(keys[0][0], _chat())

    assert (await webhook.post(**request))[0] == 200
    assert (await webhook.post(**request))[0] == 200

    assert webhook.sent == ["Bo: hello"]


async def test_kick_rejects_forged_and_replayed_requests(webhook, keys):
    forged = _signed(keys[1][0], _chat())
    stale = _signed(keys[0][0], _chat(), timestamp=_now(-3600))

    assert await webhook.post(**forged) == (401, "invalid signature")
    assert await webhook.post(**forged) == (401, "invalid signature")
    assert await webhook.post(**stale) == (401, "stale timestamp")
    assert webhook.sent == []
    # Refreshing the key is rate limited.
    assert webhook.fetches == 1


async def test_kick_follows_a_rotated_public_key(webhook, keys):
    webhook.current_key = keys[1][1]

    status, _ = await webhook.post(**_signed(keys[1][0], _chat()))

    assert status == 200
    assert webhook.platform._public_key_pem == keys[1][1]


async def test_kick_keeps_the_old_key_when_refreshing_fails(webhook, keys):
    webhook.current_key = None

    status, _ = await webhook.post(**_signed(keys[1][0], _chat()))

    assert status == 401
    assert webhook.platform._public_key_pem == keys[0][1]


async def test_kick_asks_for_redelivery_when_the_proxy_is_down(webhook, keys):
    request = _signed(keys[0][0], _chat())
    webhook.deliver = False

    assert await webhook.post(**request) == (503, "proxy unavailable")
    webhook.deliver = True
    assert (await webhook.post(**request))[0] == 200

    assert webhook.sent == ["Bo: hello"]


@pytest.mark.parametrize(
    "request_body, status",
    [
        ({"raw": b"{broken"}, 400),
        ({"raw": b"[1]"}, 400),
        ({"raw": b'{"content": "  "}'}, 202),
    ],
    ids=["not-json", "not-an-object", "no-content"],
)
async def test_kick_handles_unusable_bodies(webhook, keys, request_body, status):
    request = _signed(keys[0][0], None, **request_body)

    assert (await webhook.post(**request))[0] == status


async def test_kick_ignores_other_events(webhook):
    status, _ = await webhook.post(data=b"{}", headers={"Kick-Event-Type": "follow"})

    assert status == 202


async def test_kick_needs_a_public_key_to_verify(webhook, keys):
    webhook.platform._public_key_pem = None

    status, _ = await webhook.post(**_signed(keys[0][0], _chat()))

    assert status == 503


async def test_kick_without_verification(webhook, monkeypatch):
    platform = webhook.platform
    platform._verify_signatures = False
    platform._include_author = False
    monkeypatch.setattr(kick_live, "MAX_REMEMBERED_MESSAGES", 2)
    headers = {"Kick-Event-Type": "chat.message.sent"}

    async def post(message_id, header_id=""):
        payload = _chat(message_id, f"text {message_id or header_id}")
        extra = {"Kick-Event-Message-Id": header_id} if header_id else {}
        return await webhook.post(
            data=json.dumps(payload).encode(), headers=headers | extra
        )

    for message_id in ("a", "b", "c", "a"):
        await post(message_id)
    # Without a payload id the header id de-duplicates; without either, none.
    await post("", "h")
    await post("", "h")
    await post("")
    await post("")

    assert webhook.sent == [
        "text a",
        "text b",
        "text c",
        "text a",
        "text h",
        "text",
        "text",
    ]
    assert len(platform._seen_message_ids) == 2


class FakeKickAPI:
    def __init__(self, public_key: str) -> None:
        self.public_key = public_key
        self.token = "token"
        self.channels = [{"broadcaster_user_id": "7"}]
        self.subscription = {"data": [{"name": "chat.message.sent"}]}
        self.status = 200
        self.seen: list[tuple[str, str]] = []
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self._handle)
        self.server = TestServer(app, host="127.0.0.1")

    async def _handle(self, request):
        path = request.path
        self.seen.append((path, request.headers.get("Authorization", "")))
        if self.status != 200:
            return web.Response(status=self.status, text="denied")
        if path == "/public/v1/public-key":
            return web.json_response({"data": {"public_key": self.public_key}})
        if path == "/oauth/token":
            return web.json_response({"access_token": self.token})
        if path == "/public/v1/channels":
            return web.json_response({"data": self.channels})
        if self.subscription is None:
            return web.Response(status=200)
        return web.json_response(self.subscription)


@pytest.fixture
async def kick_api(keys, monkeypatch):
    fake = FakeKickAPI(keys[0][1])
    await fake.server.start_server()
    base = str(fake.server.make_url("")).rstrip("/")
    monkeypatch.setattr(kick_live, "KICK_API_BASE_URL", base)
    monkeypatch.setattr(kick_live, "KICK_TOKEN_URL", f"{base}/oauth/token")
    yield fake
    await fake.server.close()


async def test_kick_run_subscribes_and_serves_webhooks(kick_api, proxy, keys):
    platform = _kick_platform(
        proxy_url=proxy.url, webhook_host="127.0.0.1", webhook_port=0
    )
    runner = asyncio.create_task(platform.run())
    await _until(lambda: platform._web_runner and platform._web_runner.addresses)
    port = platform._web_runner.addresses[0][1]

    async with aiohttp.ClientSession() as session:
        url = f"http://127.0.0.1:{port}/kick/events"
        async with session.post(url, **_signed(keys[0][0], _chat())) as response:
            assert response.status == 200
    await _until(lambda: proxy.texts == ["Bo: hello"])
    runner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await runner

    assert [path for path, _ in kick_api.seen] == [
        "/public/v1/public-key",
        "/oauth/token",
        "/public/v1/channels",
        "/public/v1/events/subscriptions",
    ]
    assert kick_api.seen[-1][1] == "Bearer token"
    assert not platform.is_connected


@pytest.mark.parametrize(
    "attribute, value, message",
    [
        ("status", 401, "Kick API 401: denied"),
        ("public_key", "", "public_key"),
        ("token", "", "access_token"),
        ("channels", [], "could be resolved"),
        ("subscription", {"data": [{"error": "no"}]}, "subscription failed"),
    ],
)
async def test_kick_run_fails_loudly_and_cleans_up(
    kick_api, proxy, attribute, value, message
):
    setattr(kick_api, attribute, value)
    platform = _kick_platform(proxy_url=proxy.url)

    with pytest.raises(RuntimeError, match=message):
        await asyncio.wait_for(platform.run(), 5)

    assert not platform.is_connected
    assert platform._web_runner is None


async def test_kick_accepts_an_empty_subscription_response(kick_api):
    kick_api.subscription = None
    platform = _kick_platform()
    platform._access_token = "t"

    await platform._subscribe_chat_events(7)
    await platform.disconnect()


async def test_kick_warns_about_unresolved_channels(kick_api):
    platform = kick_live.KickLivePlatform(["a", "b"], "id", "secret")
    platform._access_token = "t"

    assert await platform._resolve_channel_ids() == [7]
    await platform.disconnect()


def test_kick_needs_a_token_for_authorization():
    with pytest.raises(RuntimeError, match="token is not available"):
        _kick_platform()._auth_headers()


@pytest.mark.parametrize("verify", [True, False])
async def test_kick_run_returns_when_disconnected(kick_api, proxy, verify):
    platform = _kick_platform(
        proxy_url=proxy.url,
        webhook_host="127.0.0.1",
        webhook_port=0,
        verify_signatures=verify,
    )
    runner = asyncio.create_task(platform.run())
    await _until(lambda: platform._web_runner and platform._web_runner.addresses)

    await platform.disconnect()

    await asyncio.wait_for(runner, 5)
    assert not platform.is_connected
    fetched_key = "/public/v1/public-key" in [path for path, _ in kick_api.seen]
    assert fetched_key is verify


async def test_kick_run_stops_without_a_proxy():
    platform = _kick_platform(proxy_url="ws://127.0.0.1:1/x")

    await asyncio.wait_for(platform.run(), 10)

    assert platform._session is None


@pytest.mark.parametrize(
    "host, verify, warned",
    [("0.0.0.0", False, True), ("127.0.0.1", False, False), ("0.0.0.0", True, False)],
)
async def test_kick_warns_when_an_open_listener_skips_verification(
    monkeypatch, host, verify, warned
):
    class Site:
        def __init__(self, runner, bind_host, port):
            self.bind_host = bind_host

        async def start(self):
            pass

    # Never actually listen on all interfaces from a test.
    monkeypatch.setattr(kick_live.web, "TCPSite", Site)
    warnings = Recorder()
    monkeypatch.setattr(kick_live.logger, "warning", warnings)
    platform = _kick_platform(webhook_host=host, verify_signatures=verify)

    await platform._start_webhook_server()
    await platform._web_runner.cleanup()

    messages = [args[0] for args, _ in warnings.calls]
    assert any("can inject" in message for message in messages) is warned
