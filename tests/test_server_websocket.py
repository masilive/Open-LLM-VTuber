"""WebSocket message handling with real groups, history and audio buffers."""

import asyncio
import json

import numpy as np
import pytest
from fastapi import WebSocketDisconnect

from src.open_llm_vtuber import chat_history_manager as history
from src.open_llm_vtuber import websocket_handler as module
from src.open_llm_vtuber.websocket_handler import WebSocketHandler
from tests.support.harness import HARNESS_CONF_UID, build_config, build_server


class Socket:
    def __init__(self, *incoming, fail_json: bool = False) -> None:
        self.sent: list[dict] = []
        self.incoming = list(incoming)
        self.fail_json = fail_json

    async def send_text(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def send_json(self, payload: dict) -> None:
        if self.fail_json:
            raise RuntimeError("closed")
        self.sent.append(payload)

    async def receive_json(self):
        item = self.incoming.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def types(self) -> list[str]:
        return [message["type"] for message in self.sent]

    def last(self) -> dict:
        return self.sent[-1]


class Vad:
    """Returns the scripted segments for any chunk."""

    def __init__(self, *segments) -> None:
        self.segments = segments

    def new_session(self) -> "Vad":
        return self

    def detect_speech(self, chunk):
        yield from self.segments


@pytest.fixture
def handler(project_dir) -> WebSocketHandler:
    server = build_server(build_config(12393))
    return WebSocketHandler(server.default_context_cache)


async def _connect(handler, uid: str) -> Socket:
    socket = Socket()
    await handler.handle_new_connection(socket, uid)
    socket.sent.clear()
    return socket


async def _send(handler, socket, uid, **message) -> None:
    await handler._route_message(socket, uid, message)


@pytest.mark.asyncio
async def test_new_client_receives_the_character_and_starts_the_mic(handler) -> None:
    socket = Socket()
    await handler.handle_new_connection(socket, "c1")

    assert socket.types() == [
        "group-update",
        "full-text",
        "set-model-and-conf",
        "group-update",
        "control",
    ]
    assert socket.sent[2]["client_uid"] == "c1"
    assert "c1" not in handler.initializing_clients


@pytest.mark.asyncio
async def test_messages_sent_while_initialising_are_replayed_in_order(
    handler,
) -> None:
    socket = Socket()
    handler.initializing_clients.add("c1")
    for message in (
        {"type": "heartbeat"},
        {"type": "request-group-info"},
        {"type": "frontend-playback-complete"},
        {"type": "nonsense"},
        {"type": "fetch-history-list"},
    ):
        await handler._route_message(socket, "c1", message)
    assert socket.types() == ["heartbeat-ack"]

    await handler.handle_new_connection(socket, "c1")

    assert socket.types()[-2:] == ["group-update", "history-list"]
    assert handler.pending_client_messages == {}


@pytest.mark.asyncio
async def test_buffered_message_failures_are_reported_and_the_rest_runs(
    handler,
) -> None:
    socket = Socket()
    handler.initializing_clients.add("c1")
    await handler._route_message(socket, "c1", {"type": "mic-audio-data", "audio": "x"})
    await handler._route_message(socket, "c1", {"type": "request-group-info"})

    await handler.handle_new_connection(socket, "c1")

    assert socket.types()[-2:] == ["error", "group-update"]


@pytest.mark.asyncio
async def test_flooding_during_initialisation_is_refused(handler) -> None:
    handler.initializing_clients.add("c1")
    for _ in range(100):
        await handler._route_message(Socket(), "c1", {"type": "fetch-configs"})

    with pytest.raises(RuntimeError, match="Too many"):
        await handler._route_message(Socket(), "c1", {"type": "fetch-configs"})


@pytest.mark.asyncio
async def test_failed_initialisation_leaves_nothing_behind(handler) -> None:
    class Broken(Socket):
        async def send_text(self, payload):
            raise RuntimeError("closed")

    with pytest.raises(RuntimeError):
        await handler.handle_new_connection(Broken(), "c1")

    assert handler.client_contexts == {} and handler.client_connections == {}
    assert handler.initializing_clients == set()
    assert "c1" not in handler.chat_group_manager.client_group_map


@pytest.mark.asyncio
async def test_bad_frames_do_not_end_the_session(handler) -> None:
    socket = await _connect(handler, "c1")
    socket.incoming = [
        ["not", "an", "object"],
        json.JSONDecodeError("bad", "", 0),
        {"no": "type"},
        {"type": "mystery"},
        {"type": "frontend-playback-complete"},
        {"type": "mic-audio-data", "audio": "not numbers"},
        {"type": "heartbeat"},
        WebSocketDisconnect(),
    ]

    with pytest.raises(WebSocketDisconnect):
        await handler.handle_websocket_communication(socket, "c1")

    assert socket.types() == ["error", "heartbeat-ack"]
    assert "not numbers" not in socket.sent[0]["message"]


@pytest.mark.asyncio
async def test_a_dead_socket_ends_the_session(handler) -> None:
    class Dead(Socket):
        async def send_text(self, payload):
            raise RuntimeError("socket is gone")

    socket = Dead({"type": "mic-audio-data", "audio": "x"})
    handler.received_data_buffers["c1"] = module.AudioBuffer()

    with pytest.raises(RuntimeError, match="gone"):
        await handler.handle_websocket_communication(socket, "c1")


@pytest.mark.asyncio
async def test_history_lifecycle(handler) -> None:
    socket = await _connect(handler, "c1")
    context = handler.client_contexts["c1"]

    await _send(handler, socket, "c1", type="create-new-history")
    uid = socket.last()["history_uid"]
    assert context.history_uid == uid
    history.store_message(HARNESS_CONF_UID, uid, "system", "hidden")
    history.store_message(HARNESS_CONF_UID, uid, "human", "hello")

    await _send(handler, socket, "c1", type="fetch-history-list")
    assert socket.last()["histories"][0]["uid"] == uid

    await _send(handler, socket, "c1", type="fetch-and-set-history", history_uid=uid)
    assert [m["content"] for m in socket.last()["messages"]] == ["hello"]

    count = len(socket.sent)
    for unknown in (None, "nope", "../../conf"):
        await _send(
            handler, socket, "c1", type="fetch-and-set-history", history_uid=unknown
        )
    await _send(handler, socket, "c1", type="delete-history")
    assert len(socket.sent) == count and context.history_uid == uid

    await _send(handler, socket, "c1", type="delete-history", history_uid="other")
    assert socket.last()["success"] is False and context.history_uid == uid
    await _send(handler, socket, "c1", type="delete-history", history_uid=uid)
    assert socket.last()["success"] is True and context.history_uid is None


@pytest.mark.asyncio
async def test_history_that_cannot_be_created_is_not_announced(
    handler, monkeypatch
) -> None:
    socket = await _connect(handler, "c1")
    monkeypatch.setattr(module, "create_new_history", lambda conf_uid: "")

    await _send(handler, socket, "c1", type="create-new-history")

    assert socket.sent == []


@pytest.mark.asyncio
async def test_microphone_audio_is_buffered(handler) -> None:
    socket = await _connect(handler, "c1")
    buffer = handler.received_data_buffers["c1"]

    await _send(handler, socket, "c1", type="mic-audio-data", audio=[0.1, 0.2])
    await _send(handler, socket, "c1", type="mic-audio-data", audio=[])

    np.testing.assert_allclose(buffer.consume(), [0.1, 0.2], rtol=1e-6)


@pytest.mark.asyncio
async def test_raw_audio_goes_through_voice_detection(handler) -> None:
    socket = await _connect(handler, "c1")
    context = handler.client_contexts["c1"]

    await _send(handler, socket, "c1", type="raw-audio-data", audio=[0.1])
    assert socket.sent == []  # VAD disabled

    voice = np.full(1024, 1000, dtype=np.int16).tobytes()
    context.vad_engine = Vad(b"<|PAUSE|>", b"<|RESUME|>", b"short", voice)
    await _send(handler, socket, "c1", type="raw-audio-data", audio=[0.1])
    await _send(handler, socket, "c1", type="raw-audio-data", audio=[])

    assert [m["text"] for m in socket.sent] == ["interrupt", "mic-audio-end"]
    assert len(handler.received_data_buffers["c1"]) == 1024


@pytest.mark.asyncio
async def test_listing_configs_and_backgrounds(handler, project_dir) -> None:
    socket = await _connect(handler, "c1")
    (project_dir / "backgrounds" / "a.PNG").write_bytes(b"x")

    await _send(handler, socket, "c1", type="fetch-backgrounds")
    assert socket.last() == {"type": "background-files", "files": ["a.PNG"]}
    await _send(handler, socket, "c1", type="fetch-configs")
    assert socket.last()["type"] == "config-files"
    await _send(handler, socket, "c1", type="switch-config")
    await _send(handler, socket, "c1", type="switch-config", file="../x.yaml")
    assert socket.last()["type"] == "error"


@pytest.mark.asyncio
async def test_init_config_request_and_heartbeat_errors(handler) -> None:
    socket = Socket()
    await _send(handler, socket, "proxy-client", type="request-init-config")
    assert socket.last()["client_uid"] == "proxy-client"

    handler.default_context_cache.live2d_model = None
    await _send(handler, socket, "proxy-client", type="request-init-config")
    assert socket.last()["model_info"] is None

    await _send(handler, Socket(fail_json=True), "c1", type="heartbeat")
    del handler._message_handlers["heartbeat"]
    await _send(handler, socket, "c1", type="heartbeat")


@pytest.mark.asyncio
async def test_new_client_without_a_live2d_model(handler) -> None:
    handler.default_context_cache.live2d_model = None
    socket = Socket()
    await handler.handle_new_connection(socket, "c1")
    assert socket.sent[2]["model_info"] is None


@pytest.mark.asyncio
async def test_group_chat_playback_and_disconnect(handler, monkeypatch) -> None:
    first = await _connect(handler, "a")
    second = await _connect(handler, "b")
    interrupts = []

    async def group_interrupt(**kwargs):
        interrupts.append((kwargs["group_id"], kwargs["heard_response"]))

    monkeypatch.setattr(module, "handle_group_interrupt", group_interrupt)
    display = {"text": "Hi", "name": "Mao"}

    await _send(handler, first, "a", type="audio-play-start", display_text=display)
    assert second.sent == []  # not in a group yet

    await _send(handler, first, "a", type="add-client-to-group", invitee_uid="b")
    second.sent.clear()
    await _send(handler, first, "a", type="audio-play-start")
    await _send(handler, first, "a", type="audio-play-start", display_text=display)
    assert second.types() == ["audio"] and second.sent[0]["forwarded"] is True

    await _send(handler, first, "a", type="interrupt-signal", text="He")
    assert interrupts == [("group_a", "He")]

    await _send(handler, second, "b", type="remove-client-from-group", target_uid="b")
    assert handler.chat_group_manager.get_group_members("a") == []
    await _send(handler, first, "a", type="add-client-to-group", invitee_uid="b")

    await handler.handle_disconnect("a")

    assert interrupts[-1][1] == ""
    assert "a" not in handler.client_contexts
    assert handler.chat_group_manager.get_client_group("b") is None


@pytest.mark.asyncio
async def test_interrupt_and_disconnect_cancel_the_running_turn(handler) -> None:
    socket = await _connect(handler, "c1")
    task = asyncio.create_task(asyncio.sleep(30))
    handler.current_conversation_tasks["c1"] = task

    await _send(handler, socket, "c1", type="interrupt-signal", text="so far")
    await asyncio.sleep(0)
    assert task.cancelled()

    second = asyncio.create_task(asyncio.sleep(30))
    handler.current_conversation_tasks["c1"] = second
    await handler.handle_disconnect("c1")
    await asyncio.sleep(0)

    assert second.cancelled()
    assert handler.current_conversation_tasks == {}
    assert handler.received_data_buffers == {}


@pytest.mark.asyncio
async def test_state_is_released_even_if_notifying_others_fails(
    handler, monkeypatch
) -> None:
    await _connect(handler, "c1")

    async def explode(**kwargs):
        raise RuntimeError("notify failed")

    monkeypatch.setattr(module, "handle_client_disconnect", explode)

    with pytest.raises(RuntimeError, match="notify failed"):
        await handler.handle_disconnect("c1")

    assert handler.client_contexts == {}


@pytest.mark.asyncio
async def test_text_input_runs_a_conversation_turn(handler) -> None:
    socket = await _connect(handler, "c1")

    await _send(handler, socket, "c1", type="text-input", text="Hello")
    task = handler.current_conversation_tasks["c1"]
    # The turn ends once the browser reports that it finished playing.
    for _ in range(1000):
        if any(m.get("text") == "backend-synth-complete" for m in socket.sent) or (
            "backend-synth-complete" in socket.types()
        ):
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    module.message_handler.handle_message("c1", {"type": "frontend-playback-complete"})
    await asyncio.wait_for(task, 30)

    assert "audio" in socket.types()


@pytest.mark.asyncio
async def test_connected_client_and_unknown_uid_edge_cases(handler) -> None:
    socket = await _connect(handler, "c1")
    await _send(handler, socket, "c1", type="request-init-config")
    assert socket.last()["client_uid"] == "c1"

    await handler.handle_disconnect("never-connected")

    assert "c1" in handler.client_contexts
