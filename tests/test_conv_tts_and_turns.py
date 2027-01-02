"""TTS task management, single conversations and shared turn helpers."""

import asyncio
import json
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.open_llm_vtuber import chat_history_manager
from src.open_llm_vtuber.agent.output_types import (
    Actions,
    AudioOutput,
    DisplayText,
    SentenceOutput,
)
from src.open_llm_vtuber.conversations import conversation_utils, tts_manager
from src.open_llm_vtuber.conversations.single_conversation import (
    process_single_conversation,
)
from src.open_llm_vtuber.conversations.tts_manager import (
    MAX_CONCURRENT_TTS,
    TTSTaskManager,
)
from src.open_llm_vtuber.conversations.types import BroadcastContext
from src.open_llm_vtuber.message_handler import message_handler


def write_wav(path: Path) -> str:
    """Write a very short silent WAV file."""
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x10" * 800)
    return str(path)


class FakeTTS:
    """Synthesize local WAV files, optionally slow or failing."""

    def __init__(self, directory: Path):
        """Initialize in an empty directory."""
        self.directory = directory
        self.gate = None
        self.active = 0
        self.peak = 0
        self.texts = []
        self.removed = []

    async def async_generate_audio(self, text, file_name_no_ext):
        """Generate one file. ``fail`` raises and ``none`` returns nothing."""
        self.texts.append(text)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.gate:
                await self.gate.wait()
            elif text.startswith("slow"):
                await asyncio.sleep(0.05)
            if text.startswith("fail"):
                raise OSError("engine down")
            if text.startswith("none"):
                return None
            return write_wav(self.directory / f"{file_name_no_ext}.wav")
        finally:
            self.active -= 1

    def remove_file(self, filepath, verbose=True):
        """Delete and record a generated file."""
        self.removed.append(filepath)
        Path(filepath).unlink(missing_ok=True)


class Client:
    """A frontend that confirms playback when asked to."""

    def __init__(self, uid="solo", confirm=True):
        """Initialize the client."""
        self.uid = uid
        self.confirm = confirm
        self.messages = []

    async def send(self, raw):
        """Record a message from the server."""
        message = json.loads(raw)
        self.messages.append(message)
        if self.confirm and message["type"] == "backend-synth-complete":
            asyncio.get_running_loop().call_soon(
                message_handler.handle_message,
                self.uid,
                {"type": "frontend-playback-complete"},
            )

    def types(self):
        """List message types, expanding control messages."""
        return [
            m["text"] if m["type"] == "control" else m["type"] for m in self.messages
        ]


def sentence(text, spoken=None) -> SentenceOutput:
    """Build an agent sentence."""
    return SentenceOutput(
        display_text=DisplayText(text=text),
        tts_text=text if spoken is None else spoken,
        actions=Actions(),
    )


class Agent:
    """Yield scripted items; exceptions in the script are raised."""

    def __init__(self, *items, failed=False):
        """Initialize with the items of every reply."""
        self.items = items
        self.last_response_failed = failed
        self.inputs = []
        self.heard = []

    def observe_user_message(self, text):
        """Record what the human said."""
        self.heard.append(text)

    async def chat(self, batch_input):
        """Stream the scripted reply."""
        self.inputs.append(batch_input)
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item


def make_context(tmp_path, agent, history_uid="", **overrides):
    """Build the parts of a service context a conversation reads."""
    values = dict(
        asr_engine=None,
        agent_engine=agent,
        live2d_model=None,
        tts_engine=FakeTTS(tmp_path),
        translate_engine=None,
        history_uid=history_uid,
        character_config=SimpleNamespace(
            human_name="Human",
            character_name="Ann",
            avatar="ann.png",
            conf_uid="conf",
        ),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


async def converse(context, client, user_input="hello", **kwargs):
    """Run one single-user turn."""
    return await process_single_conversation(
        context=context,
        websocket_send=client.send,
        client_uid=client.uid,
        user_input=user_input,
        **kwargs,
    )


@pytest.fixture
def history(tmp_path, monkeypatch):
    """Create a real chat history in a temporary directory."""
    monkeypatch.chdir(tmp_path)
    return chat_history_manager.create_new_history("conf")


def stored(history) -> list[tuple[str, str]]:
    """Read back the stored messages."""
    return [
        (m["role"], m["content"])
        for m in chat_history_manager.get_history("conf", history)
    ]


# TTS manager


async def speak(manager, engine, send, text):
    """Queue one sentence."""
    await manager.speak(
        tts_text=text,
        display_text=DisplayText(text=text),
        actions=None,
        live2d_model=None,
        tts_engine=engine,
        websocket_send=send,
    )


def texts_of(client):
    """List the display texts of delivered audio."""
    return [m["display_text"]["text"] for m in client.messages]


async def test_audio_is_delivered_in_order_with_bounded_concurrency(tmp_path):
    """Synthesis runs in parallel, but never too much of it."""
    engine, client, manager = FakeTTS(tmp_path), Client(), TTSTaskManager()
    texts = ["slow 0", "...", "fail 2", "none 3"] + [f"slow {i}" for i in range(4, 12)]

    for text in texts:
        await speak(manager, engine, client.send, text)
    await asyncio.gather(*manager.task_list)
    await manager.wait_for_delivery()

    assert texts_of(client) == texts
    assert engine.peak == MAX_CONCURRENT_TTS
    assert [m["audio"] is None for m in client.messages[:4]] == [
        False,
        True,
        True,
        True,
    ]
    assert list(tmp_path.glob("*.wav")) == []
    assert manager.has_output
    manager.clear()
    assert not manager.has_output


async def test_silent_text_alone_starts_the_sender(tmp_path):
    """A punctuation-only sentence is delivered without synthesis."""
    engine, client, manager = FakeTTS(tmp_path), Client(), TTSTaskManager()

    await speak(manager, engine, client.send, " . ")
    await manager.wait_for_delivery()

    assert engine.texts == []
    assert client.messages[0]["audio"] is None
    manager.clear()


async def test_a_failed_send_does_not_stall_delivery(tmp_path):
    """Later payloads are still processed when the socket errors."""
    engine, manager = FakeTTS(tmp_path), TTSTaskManager()
    attempts = []

    async def broken(message):
        attempts.append(message)
        raise ConnectionError("gone")

    await speak(manager, engine, broken, "one")
    await speak(manager, engine, broken, "two")
    await asyncio.gather(*manager.task_list)

    await asyncio.wait_for(manager.wait_for_delivery(), 5)

    assert len(attempts) == 2
    manager.clear()


@pytest.mark.parametrize("silent", [False, True])
async def test_speaking_again_right_after_clear(tmp_path, silent):
    """A cancelled sender is replaced even before it has finished."""
    engine, client, manager = FakeTTS(tmp_path), Client(), TTSTaskManager()
    await speak(manager, engine, client.send, "one")
    await asyncio.gather(*manager.task_list)
    await manager.wait_for_delivery()

    manager.clear()
    await speak(manager, engine, client.send, "..." if silent else "two")
    await asyncio.gather(*manager.task_list)
    await asyncio.wait_for(manager.wait_for_delivery(), 5)

    assert len(client.messages) == 2
    manager.clear()
    manager.clear()


@pytest.mark.parametrize("outcome", ["ok", "fail", "none"])
async def test_clear_cancels_synthesis_and_removes_late_files(tmp_path, outcome):
    """Interrupted replies leave no audio behind."""
    engine, client, manager = FakeTTS(tmp_path), Client(), TTSTaskManager()
    engine.gate = asyncio.Event()
    for _ in range(MAX_CONCURRENT_TTS + 1):
        await speak(manager, engine, client.send, outcome)
    tasks = list(manager.task_list)
    await asyncio.sleep(0.01)

    manager.clear()
    await asyncio.wait(tasks)
    engine.gate.set()
    for _ in range(20):
        await asyncio.sleep(0.01)

    assert all(task.cancelled() for task in tasks)
    assert client.messages == []
    assert len(engine.texts) == MAX_CONCURRENT_TTS
    assert list(tmp_path.glob("*.wav")) == []
    assert len(engine.removed) == (MAX_CONCURRENT_TTS if outcome == "ok" else 0)


async def test_clear_while_the_payload_is_being_built(tmp_path, monkeypatch):
    """The file already on disk is removed when cancelled afterwards."""
    engine, client, manager = FakeTTS(tmp_path), Client(), TTSTaskManager()
    building = asyncio.Event()

    async def slow_payload(**kwargs):
        building.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(tts_manager, "async_prepare_audio_payload", slow_payload)
    await speak(manager, engine, client.send, "text")
    [task] = manager.task_list
    await building.wait()

    manager.clear()
    await asyncio.wait([task])

    assert task.cancelled()
    assert len(engine.removed) == 1
    assert list(tmp_path.glob("*.wav")) == []


# Single conversation


async def test_turn_stores_both_sides_and_forwards_tool_status(tmp_path, history):
    """A whole turn with tool status, audio output and history."""
    audio = AudioOutput(
        audio_path=write_wav(tmp_path / "evi.wav"),
        display_text=DisplayText(text="Aloud."),
        transcript="Aloud.",
        actions=Actions(),
    )
    agent = Agent(
        {"type": "tool_call_status", "status": "running"},
        {"type": "something-else"},
        sentence("Hi."),
        audio,
    )
    client = Client()

    response = await converse(make_context(tmp_path, agent, history), client)

    assert response == "Hi.Aloud."
    assert stored(history) == [("human", "hello"), ("ai", "Hi.Aloud.")]
    status = next(m for m in client.messages if m["type"] == "tool_call_status")
    assert status["name"] == "Ann"
    assert client.types().count("conversation-chain-end") == 1
    assert client.types().count("backend-synth-complete") == 1


async def test_voice_input_is_transcribed(tmp_path):
    """Audio is transcribed and echoed to the client; images are forwarded."""

    class ASR:
        async def async_transcribe_np(self, audio):
            return f"{len(audio)} samples"

    agent, client = Agent(), Client()
    context = make_context(tmp_path, agent, asr_engine=ASR())
    image = {"source": "camera", "data": "data:image/png;base64,A", "mime_type": "x"}

    await converse(
        context,
        client,
        np.zeros(3, dtype=np.float32),
        images=[image],
        session_emoji="t",
    )

    assert {"type": "user-input-transcription", "text": "3 samples"} in client.messages
    assert agent.inputs[0].images[0].data == image["data"]
    assert "backend-synth-complete" not in client.types()


@pytest.mark.parametrize("user_input", ["", "  \n", None])
async def test_empty_input_does_not_reach_the_llm(tmp_path, history, user_input):
    """Silence ends the turn at once and is not stored."""
    agent, client = Agent(sentence("?")), Client()

    response = await converse(
        make_context(tmp_path, agent, history), client, user_input
    )

    assert response == ""
    assert agent.inputs == []
    assert stored(history) == []
    assert client.types()[-1] == "conversation-chain-end"


async def test_agent_failure_keeps_details_private(tmp_path, history):
    """The client is told something failed, not what the exception said."""
    agent = Agent(sentence("Partial."), RuntimeError("token sk-secret rejected"))
    client = Client()

    response = await converse(make_context(tmp_path, agent, history), client)

    assert response == "Partial."
    assert "sk-secret" not in json.dumps(client.messages)
    assert "error" in client.types()
    assert client.types()[-1] == "conversation-chain-end"
    assert stored(history)[-1] == ("ai", "Partial.")


async def test_provider_error_text_is_not_saved(tmp_path, history):
    """Error messages shown to the user are not part of the history."""
    agent = Agent(sentence("Error calling."), failed=True)

    await converse(make_context(tmp_path, agent, history), Client())

    assert stored(history) == [("human", "hello")]


async def test_proactive_turn_skips_the_history_of_the_prompt(tmp_path, history):
    """The proactive prompt itself is not stored."""
    agent = Agent(sentence("Hey."))

    await converse(
        make_context(tmp_path, agent, history),
        Client(),
        metadata={"skip_history": True},
    )

    assert stored(history) == [("ai", "Hey.")]


@pytest.mark.parametrize("socket_broken", [False, True])
async def test_fatal_error_ends_the_chain_and_propagates(tmp_path, socket_broken):
    """The original error survives even if reporting it fails."""

    class ASR:
        async def async_transcribe_np(self, audio):
            client.broken = socket_broken
            raise ValueError("bad audio")

    class Breakable(Client):
        broken = False

        async def send(self, raw):
            if self.broken:
                raise ConnectionError("closed")
            await super().send(raw)

    client = Breakable()
    context = make_context(tmp_path, Agent(), asr_engine=ASR())

    with pytest.raises(ValueError, match="bad audio"):
        await converse(context, client, np.zeros(1, dtype=np.float32))

    if not socket_broken:
        assert client.types()[-2:] == ["error", "conversation-chain-end"]


async def test_cancellation_propagates_and_cleans_up(tmp_path):
    """A cancelled turn stops its synthesis."""
    agent = Agent(sentence("one"), asyncio.CancelledError())
    context = make_context(tmp_path, agent)

    with pytest.raises(asyncio.CancelledError):
        await converse(context, Client())


# Turn helpers


async def test_translation_runs_off_the_loop_with_fallback(tmp_path):
    """A blocking translator must not stall other clients."""
    threads = []

    class Translator:
        def translate(self, text):
            threads.append(threading.current_thread())
            if text == "boom":
                raise RuntimeError("quota")
            return f"translated {text}"

    agent = Agent(sentence("a", "hello"), sentence("b", "boom"), sentence("c", "?!"))
    context = make_context(tmp_path, agent, translate_engine=Translator())

    await converse(context, Client())

    assert context.tts_engine.texts == ["translated hello", "boom"]
    assert len(threads) == 2
    assert threading.current_thread() not in threads


async def test_output_processing_errors_are_contained(tmp_path):
    """A broken output is reported without internal details."""
    client = Client()
    broken = AudioOutput(
        audio_path=str(tmp_path / "missing.wav"),
        display_text=DisplayText(text="x"),
        transcript="x",
        actions=Actions(),
    )
    character = make_context(tmp_path, None).character_config

    for output in (broken, SimpleNamespace(display_text=DisplayText(text="y"))):
        result = await conversation_utils.process_agent_output(
            output, character, None, None, client.send, TTSTaskManager()
        )
        assert result == ""

    [error] = client.messages
    assert error["type"] == "error"
    assert "missing.wav" not in error["message"]


async def test_playback_wait_times_out(monkeypatch):
    """A client that never confirms does not block its turn forever."""
    monkeypatch.setattr(conversation_utils, "PLAYBACK_TIMEOUT_SECONDS", 0.01)
    client = Client(confirm=False)
    manager = TTSTaskManager()
    await speak(manager, None, client.send, "...")

    await asyncio.wait_for(
        conversation_utils.finalize_conversation_turn(manager, client.send, "u"), 5
    )

    assert client.types() == ["audio", "backend-synth-complete"]
    manager.clear()


async def test_chain_end_is_not_sent_twice_to_the_speaker():
    """The group broadcast skips the client that was told directly."""
    client, broadcasts = Client(), []

    async def broadcast(members, message, exclude_uid=None):
        broadcasts.append((message.get("text", message["type"]), exclude_uid))

    context = BroadcastContext(broadcast, ["a", "b"], "a")

    await conversation_utils.finalize_conversation_turn(
        TTSTaskManager(), client.send, "a", context
    )

    assert client.types() == ["force-new-message", "conversation-chain-end"]
    assert broadcasts == [
        ("force-new-message", "a"),
        ("conversation-chain-end", "a"),
    ]


@pytest.mark.parametrize(
    "metadata, heard", [(None, ["yes"]), ({"proactive_speak": True}, [])]
)
async def test_only_the_human_is_heard(tmp_path, metadata, heard):
    agent = Agent()
    context = make_context(tmp_path, agent)

    async def send(message):
        """Discard outgoing messages."""

    await process_single_conversation(context, send, "a", "yes", metadata=metadata)

    assert agent.heard == heard


async def test_a_held_tool_call_is_written_into_the_chat(tmp_path, history):
    status = {
        "type": "tool_call_status",
        "status": "error",
        "approval_request": 'fetch_content {"url": "http://example.test"}',
    }
    client = Client()
    context = make_context(tmp_path, Agent(status, sentence("May I?")), history)

    response = await converse(context, client)

    shown = [m for m in client.messages if m["type"] == "audio"]
    assert shown[0]["audio"] is None
    assert shown[0]["display_text"]["text"] == (
        '[Approval needed] Reply "yes" to run: '
        'fetch_content {"url": "http://example.test"} '
    )
    assert shown[0]["display_text"]["name"] == "Ann"
    # The server's notice is not the AI's reply.
    assert response == "May I?"
    assert stored(history) == [("human", "hello"), ("ai", "May I?")]
