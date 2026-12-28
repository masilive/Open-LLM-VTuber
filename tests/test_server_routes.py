"""HTTP and WebSocket routes of the real server with deterministic engines."""

import asyncio
import io
import wave

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.open_llm_vtuber import routes
from src.open_llm_vtuber.security import OriginPolicy
from tests.support.harness import FAKE_TRANSCRIPT, build_config, build_server

FOREIGN = {"origin": "https://evil.example"}


def _wav(samples=1600, rate=16000, channels=1, width=2) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(b"\x00\x40"[:width] * samples * channels)
    return buffer.getvalue()


@pytest.fixture
def server(project_dir):
    return build_server(build_config(12393))


@pytest.fixture
def client(server):
    # The loopback Host check needs a local host name.
    with TestClient(server.app, base_url="http://127.0.0.1") as test_client:
        yield test_client


def _upload(client, data: bytes, **kwargs):
    return client.post("/asr", files={"file": ("a.wav", data, "audio/wav")}, **kwargs)


def test_wav_uploads_are_mixed_down_and_resampled() -> None:
    mono = routes.decode_wav(_wav())
    assert mono.dtype == np.float32 and mono.shape == (1600,)
    assert mono[0] == pytest.approx(0.5)

    stereo = routes.decode_wav(_wav(samples=800, rate=8000, channels=2))
    assert stereo.shape == (1600,)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "Invalid WAV"),
        (b"not a wav file at all", "Invalid WAV"),
        (_wav(width=1), "16-bit"),
        (_wav(samples=0), "Empty"),
    ],
)
def test_unusable_uploads_are_rejected(data, message) -> None:
    with pytest.raises(ValueError, match=message):
        routes.decode_wav(data)


def test_sentences_keep_decimals_together() -> None:
    assert routes.split_tts_sentences("Pi is 3.14. Yes!  好。行\n\n end ") == [
        "Pi is 3.14.",
        "Yes!",
        "好。",
        "行",
        "end",
    ]


def test_asr_endpoint(client, server, monkeypatch) -> None:
    assert _upload(client, _wav()).json() == {"text": FAKE_TRANSCRIPT}
    assert _upload(client, _wav(), headers=FOREIGN).status_code == 403
    assert _upload(client, b"junk").status_code == 400
    # Long clips are decoded off the event loop, with the same result.
    monkeypatch.setattr(routes, "INLINE_DECODE_BYTES", 10)
    assert _upload(client, _wav()).json() == {"text": FAKE_TRANSCRIPT}
    assert _upload(client, b"not a wav at all, but long").status_code == 400
    monkeypatch.undo()

    monkeypatch.setattr(routes, "MAX_ASR_UPLOAD_BYTES", 10)
    assert _upload(client, _wav()).status_code == 413
    monkeypatch.undo()

    async def explode(audio):
        raise RuntimeError("secret detail")

    server.default_context_cache.asr_engine.async_transcribe_np = explode
    response = _upload(client, _wav())
    assert response.status_code == 500
    assert "secret" not in response.text


def _speak(socket, payload) -> list[dict]:
    socket.send_json(payload)
    replies = [socket.receive_json()]
    while replies[-1]["status"] == "partial":
        replies.append(socket.receive_json())
    return replies


def test_tts_socket_streams_sentences_and_reports_errors(client, server) -> None:
    with client.websocket_connect("/tts-ws") as socket:
        replies = _speak(socket, {"text": "One. Two."})
        assert [r["status"] for r in replies] == ["partial", "partial", "complete"]
        assert client.get("/" + replies[0]["audioPath"].replace("\\", "/")).is_success

        socket.send_text("{not json")
        assert socket.receive_json()["message"] == "Invalid JSON"

        # Frames without usable text are ignored.
        for ignored in ([1], {"text": ""}, {"text": 5}):
            socket.send_json(ignored)
        too_long = {"text": "a" * (routes.MAX_TTS_TEXT_CHARS + 1)}
        assert "exceeds" in _speak(socket, too_long)[0]["message"]

        async def nothing(**kwargs):
            return None

        server.default_context_cache.tts_engine.async_generate_audio = nothing
        assert _speak(socket, {"text": "Three."})[0]["status"] == "error"


def test_tts_socket_keeps_a_bounded_number_of_files(
    client, server, monkeypatch, project_dir
) -> None:
    monkeypatch.setattr(routes, "MAX_TTS_FILES", 2)
    with client.websocket_connect("/tts-ws") as socket:
        _speak(socket, {"text": "a. b. c. d."})

    assert len(list((project_dir / "cache").glob("*.wav"))) == 2


def test_tts_socket_closes_on_unexpected_frames(client) -> None:
    with client.websocket_connect("/tts-ws") as socket:
        socket.send_bytes(b"binary")
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()


@pytest.mark.parametrize("path", ["/client-ws", "/tts-ws"])
def test_foreign_pages_cannot_open_sockets(client, path) -> None:
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(path, headers=FOREIGN):
            pass
    assert closed.value.code == routes.POLICY_VIOLATION


def test_client_socket_initialises_and_answers(client) -> None:
    with client.websocket_connect("/client-ws") as socket:
        socket.send_json({"type": "heartbeat"})
        types = [socket.receive_json()["type"]]
        while types[-1] != "heartbeat-ack":
            types.append(socket.receive_json()["type"])
        assert {"full-text", "set-model-and-conf"} <= set(types)


def test_web_tool_redirects_and_model_listing(client, project_dir) -> None:
    for path in ("/web-tool", "/web_tool"):
        response = client.get(path, follow_redirects=False)
        assert response.headers["location"] == "/web-tool/index.html"

    models = project_dir / "live2d-models"
    (models / "plain").mkdir()
    (models / "plain" / "plain.model3.json").write_text("{}", encoding="utf-8")
    (models / "not-a-model").mkdir()
    (models / "readme.txt").write_text("x", encoding="utf-8")

    info = client.get("/live2d-models/info").json()
    characters = {c["name"]: c for c in info["characters"]}
    assert info["count"] == 2
    assert characters["mao_pro"]["avatar"] == "live2d-models/mao_pro/mao_pro.png"
    assert characters["plain"]["avatar"] is None


def test_model_listing_without_a_model_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    app = FastAPI()
    app.include_router(routes.init_webtool_routes(default_context_cache=None))

    assert TestClient(app).get("/live2d-models/info").status_code == 404


class ScriptedSocket:
    """Calls a route's endpoint directly to reach failures a client cannot."""

    headers: dict = {}

    def __init__(self, incoming=(), fail_send: Exception | None = None) -> None:
        self.incoming = list(incoming)
        self.fail_send = fail_send
        self.closed = False

    async def accept(self) -> None:
        return None

    async def receive_json(self):
        item = self.incoming.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def send_json(self, message) -> None:
        if self.fail_send:
            raise self.fail_send

    async def close(self, code: int = 1000) -> None:
        self.closed = True


def _endpoint(router, path: str):
    return next(route.endpoint for route in router.routes if route.path == path)


@pytest.mark.asyncio
async def test_tts_client_leaving_mid_stream_is_not_an_error(server) -> None:
    router = routes.init_webtool_routes(server.default_context_cache)
    socket = ScriptedSocket([{"text": "Hi."}], fail_send=WebSocketDisconnect())

    await _endpoint(router, "/tts-ws")(socket)

    assert socket.closed is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [WebSocketDisconnect(), RuntimeError("boom")], ids=["gone", "error"]
)
async def test_client_socket_failures_release_the_client(monkeypatch, failure) -> None:
    released = []

    class Handler:
        def __init__(self, context) -> None:
            self.initializing_clients = set()

        async def handle_new_connection(self, websocket, client_uid):
            raise failure

        async def handle_websocket_communication(self, websocket, client_uid):
            await asyncio.sleep(10)

        async def handle_disconnect(self, client_uid):
            released.append(client_uid)

    monkeypatch.setattr(routes, "WebSocketHandler", Handler)
    endpoint = _endpoint(routes.init_client_ws_route(None), "/client-ws")

    if isinstance(failure, WebSocketDisconnect):
        await endpoint(ScriptedSocket())
    else:
        with pytest.raises(RuntimeError, match="boom"):
            await endpoint(ScriptedSocket())

    assert len(released) == 1


@pytest.mark.asyncio
async def test_communication_ending_first_cancels_initialisation(monkeypatch) -> None:
    cancelled = []

    class Handler:
        def __init__(self, context) -> None:
            self.initializing_clients = set()

        async def handle_new_connection(self, websocket, client_uid):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.append(client_uid)
                raise

        async def handle_websocket_communication(self, websocket, client_uid):
            return None

    monkeypatch.setattr(routes, "WebSocketHandler", Handler)

    await _endpoint(routes.init_client_ws_route(None), "/client-ws")(ScriptedSocket())

    assert len(cancelled) == 1


@pytest.mark.asyncio
async def test_proxy_route_checks_origin_and_reports_errors(monkeypatch) -> None:
    seen = []

    class Proxy:
        def __init__(self, server_url) -> None:
            self.server_url = server_url

        async def handle_client_connection(self, websocket):
            seen.append(websocket)
            raise RuntimeError("proxy broke")

    monkeypatch.setattr(routes, "ProxyHandler", Proxy)
    router = routes.init_proxy_route("ws://x", OriginPolicy("localhost"))
    endpoint = _endpoint(router, "/proxy-ws")

    rejected = ScriptedSocket()
    rejected.headers = {"origin": "https://evil.example", "host": "127.0.0.1"}
    await endpoint(rejected)
    assert rejected.closed and seen == []

    with pytest.raises(RuntimeError, match="proxy broke"):
        await endpoint(ScriptedSocket())
