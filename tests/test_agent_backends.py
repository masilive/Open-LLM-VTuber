"""Hume and Letta agents, the agent factory and the output pipeline."""

import asyncio
import base64
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import websockets
from websockets.protocol import State

from src.open_llm_vtuber import chat_history_manager
from src.open_llm_vtuber.agent import agent_factory, transformers
from src.open_llm_vtuber.agent.agents import hume_ai, letta_agent
from src.open_llm_vtuber.agent.agents.basic_memory_agent import BasicMemoryAgent
from src.open_llm_vtuber.agent.agents.hume_ai import HumeAIAgent
from src.open_llm_vtuber.agent.agents.letta_agent import LettaAgent
from src.open_llm_vtuber.agent.input_types import (
    BatchInput,
    ImageData,
    ImageSource,
    TextData,
    TextSource,
)
from src.open_llm_vtuber.agent.output_types import (
    Actions,
    BaseOutput,
    DisplayText,
)
from src.open_llm_vtuber.config_manager import TranslatorConfig, TTSPreprocessorConfig
from src.open_llm_vtuber.utils.sentence_divider import (
    SentenceWithTags,
    TagInfo,
    TagState,
)


def ask(*texts, images=None) -> BatchInput:
    """Build a batch input from strings."""
    return BatchInput(
        texts=[TextData(TextSource.INPUT, text) for text in texts], images=images
    )


async def collect(stream) -> list:
    """Drain an async iterator."""
    return [item async for item in stream]


# Output types and pipeline


def test_output_values_serialize():
    """Actions drop unset fields; display text formats itself."""
    assert Actions(sounds=["a"]).to_dict() == {"sounds": ["a"]}
    assert DisplayText("hi", "Ann").to_dict() == {
        "text": "hi",
        "name": "Ann",
        "avatar": None,
    }
    assert str(DisplayText("hi", "Ann")) == "Ann: hi"
    assert BaseOutput.__aiter__(None) is None


class Expressions:
    """Stand in for a Live2D model's emotion lookup."""

    def extract_emotion(self, text):
        """Find one expression in text containing ``joy``."""
        return [3] if "joy" in text else []


def source(*items):
    """Make an async generator function yielding ``items``."""

    async def generate(*args):
        for item in items:
            yield item

    return generate


def pipeline(items, live2d=None, config=None):
    """Run items through the full decorator chain."""
    decorated = transformers.tts_filter(config)(
        transformers.display_processor()(
            transformers.actions_extractor(live2d)(
                transformers.sentence_divider(
                    faster_first_response=False,
                    segment_method="regex",
                    valid_tags=["think"],
                )(source(*items))
            )
        )
    )
    return collect(decorated())


async def test_pipeline_marks_thoughts_and_extracts_expressions():
    """Think tags are shown as parentheses and never spoken."""
    status = {"type": "tool_call_status"}

    outputs = await pipeline(
        ["<think>joy inside.</think>", status, "Such joy [3]!", " Calm."],
        Expressions(),
    )

    spoken = [o for o in outputs if o is not status]
    assert [o.display_text.text for o in spoken] == [
        "(",
        "joy inside.",
        ")",
        "Such joy [3]!",
        "Calm.",
    ]
    assert [o.tts_text for o in spoken] == ["", "", "", "Such joy !", "Calm."]
    assert [o.actions.expressions for o in spoken] == [None, [3], None, [3], None]
    assert status in outputs


async def test_pipeline_honours_the_preprocessor_config():
    """Filters can be switched off."""
    config = TTSPreprocessorConfig(
        remove_special_char=False,
        ignore_brackets=False,
        translator_config=TranslatorConfig(
            translate_audio=False, translate_provider="deeplx"
        ),
    )

    [output] = await pipeline(["Keep [this] 😊."], config=config)

    assert output.tts_text == "Keep [this] 😊."
    assert output.actions.expressions is None
    assert await collect(output) == [
        (output.display_text, output.tts_text, output.actions)
    ]


async def test_pipeline_stages_drop_unexpected_items():
    """Each stage ignores items of the wrong shape and passes dictionaries."""
    sentence = SentenceWithTags("s", [TagInfo("", TagState.NONE)])
    for stage in (
        transformers.actions_extractor(None),
        transformers.display_processor(),
        transformers.tts_filter(None),
    ):
        assert await collect(stage(source(42, {"k": 1}))()) == [{"k": 1}]
    [(kept, actions)] = await collect(
        transformers.actions_extractor(None)(source(sentence))()
    )
    assert kept is sentence
    assert actions == Actions()


# Letta


class FakeStream:
    """A blocking stream like the Letta SDK returns."""

    def __init__(self, tokens, close_error=None):
        """Initialize with tokens to stream."""
        self.tokens = tokens
        self.closed = 0
        self.close_error = close_error
        self.threads = set()

    def __iter__(self):
        """Yield tokens, recording the thread that reads them."""
        for token in self.tokens:
            self.threads.add(threading.current_thread())
            yield token

    def close(self):
        """Record the close."""
        self.closed += 1
        if self.close_error:
            raise self.close_error


def token(content, kind="assistant_message"):
    """Build a Letta stream message."""
    return SimpleNamespace(message_type=kind, content=content)


@pytest.mark.parametrize("method", ["stream", "create_stream"])
async def test_letta_streams_assistant_text_off_the_loop(method):
    """Both SDK method names work and only assistant text is spoken."""
    stream = FakeStream(
        [
            token("Hello. ", "reasoning_message"),
            token("Hi "),
            token([SimpleNamespace(text="there."), object()]),
        ]
    )
    agent = LettaAgent(
        live2d_model=None,
        id="agent-1",
        segment_method="regex",
        faster_first_response=False,
    )
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return stream

    agent.client = SimpleNamespace(
        agents=SimpleNamespace(messages=SimpleNamespace(**{method: create}))
    )

    outputs = await collect(agent.chat(ask("question")))

    assert [o.display_text.text for o in outputs] == ["Hi there."]
    assert requests == [
        {
            "agent_id": "agent-1",
            "messages": [{"role": "user", "content": "question"}],
            "stream_tokens": True,
        }
    ]
    assert stream.closed == 1
    assert threading.current_thread() not in stream.threads


def test_letta_formats_clipboard_and_images():
    """Images are not uploaded; the text part is kept."""
    agent = LettaAgent(live2d_model=None, id="a", host="h", port=1)
    image = ImageData(ImageSource.CAMERA, "data:image/png;base64,AA==", "image/png")
    batch = BatchInput(
        texts=[
            TextData(TextSource.INPUT, "a"),
            TextData(TextSource.CLIPBOARD, "b"),
            TextData("other", "c"),
        ],
        images=[image],
    )

    [message] = agent._to_messages(batch)

    assert message["content"] == [{"type": "text", "text": "a\n[Clipboard content: b]"}]
    assert agent.url == "http://h:1"
    assert agent.new_session() is agent
    assert agent.handle_interrupt("x") is None
    assert agent.set_memory_from_history("c", "h") is None


async def test_blocking_iteration_tolerates_streams_that_cannot_close():
    """A plain iterable, or one still busy after a cancel, is handled."""
    agent = LettaAgent(live2d_model=None, id="a")
    busy = FakeStream([1, 2], close_error=ValueError("already executing"))

    assert await collect(agent.generator_to_async([1, 2])) == [1, 2]
    assert await collect(agent.generator_to_async(busy)) == [1, 2]
    assert busy.closed == 1


# Hume


class FakeSocket:
    """One Hume EVI connection replaying scripted server messages."""

    def __init__(self, *messages, fail_on_send=False, fail_after=False):
        """Initialize with the messages the server sends."""
        self.messages = list(messages)
        self.sent = []
        self.state = State.OPEN
        self.closed = 0
        self.fail_on_send = fail_on_send
        self.fail_after = fail_after

    async def send(self, data):
        """Record a client message."""
        if self.fail_on_send:
            raise websockets.exceptions.ConnectionClosedError(None, None)
        self.sent.append(json.loads(data))

    async def close(self):
        """Close the connection."""
        self.closed += 1
        self.state = State.CLOSED

    async def __aiter__(self):
        """Yield queued messages; each is consumed once."""
        while self.messages:
            message = self.messages.pop(0)
            yield message if isinstance(message, str) else json.dumps(message)
        if self.fail_after:
            raise websockets.exceptions.ConnectionClosedError(None, None)


def metadata(group="group-1"):
    """Build the greeting of a new connection."""
    return {"type": "chat_metadata", "chat_group_id": group}


def answer(text="Hello", audio=b"wav"):
    """Build the messages of one spoken reply."""
    return [
        {"type": "assistant_message", "id": "m", "message": {"content": text}},
        {
            "type": "audio_output",
            "id": "m",
            "data": base64.b64encode(audio).decode(),
        },
        {"type": "assistant_end"},
    ]


@pytest.fixture
def hume(tmp_path, monkeypatch):
    """Provide an agent and the sockets its connections will receive."""
    monkeypatch.chdir(tmp_path)
    sockets, urls = [], []

    async def connect(url):
        urls.append(url)
        item = sockets.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(hume_ai.websockets, "connect", connect)
    agent = HumeAIAgent(api_key="k&y", config_id="cfg", idle_timeout=60)
    return SimpleNamespace(agent=agent, sockets=sockets, urls=urls)


async def test_hume_reply_is_audio_that_is_deleted_afterwards(hume):
    """The cached audio exists while it is consumed, then is removed."""
    socket = FakeSocket(
        metadata(),
        "not json",
        {"type": "user_message"},
        {"type": "audio_output", "id": "other", "data": ""},
        {"type": "tool_error_message", "error": "x"},
        *answer(),
    )
    hume.sockets.append(socket)
    batch = ask("hi", images=[ImageData(ImageSource.CAMERA, "d", "image/png")])
    seen = []

    async for output in hume.agent.chat(batch):
        path = Path(output.audio_path)
        seen.append((path.read_bytes(), output.transcript, output.display_text.text))
        [(audio_path, _, transcript, _)] = await collect(output)
        assert (audio_path, transcript) == (output.audio_path, "Hello")

    assert seen == [(b"wav", "Hello", "Hello")]
    assert list(Path("cache").iterdir()) == []
    assert socket.sent == [{"type": "user_input", "text": "hi"}]
    assert "api_key=k%26y&config_id=cfg" in hume.urls[0]
    await hume.agent.close()
    assert socket.closed == 1


async def test_hume_reconnects_once_after_a_dropped_connection(hume):
    """A send on a dead socket is retried on a new one."""
    dead = FakeSocket(metadata(), fail_on_send=True)
    alive = FakeSocket(metadata(), *answer())
    hume.sockets.extend([dead, alive])

    outputs = await collect(hume.agent.chat(ask()))

    assert len(outputs) == 1
    assert alive.sent == [{"type": "user_input", "text": ""}]
    assert dead.closed == 1
    assert "resumed_chat_group_id=group-1" in hume.urls[1]
    await hume.agent.close()


@pytest.mark.parametrize(
    "sockets",
    [
        [
            FakeSocket(metadata(), fail_on_send=True),
            FakeSocket(metadata(), fail_on_send=True),
        ],
        [FakeSocket(metadata(), *answer()[:2], fail_after=True)],
    ],
    ids=["twice", "after-output"],
)
async def test_hume_gives_up(hume, sockets):
    """It neither retries forever nor repeats a partly delivered reply."""
    hume.sockets.extend(sockets)

    with pytest.raises(ConnectionError, match="connection closed"):
        await collect(hume.agent.chat(ask("hi")))

    assert hume.sockets == []
    await hume.agent.close()


async def test_hume_connection_error_does_not_leak_the_key(hume):
    """The API key is part of the URL, which must not reach error text."""
    hume.sockets.append(OSError("cannot reach wss://x?api_key=k%26y"))

    with pytest.raises(ConnectionError) as error:
        await hume.agent.connect()

    assert "k%26y" not in str(error.value)
    assert error.value.__cause__ is None
    await hume.agent.close()


async def test_hume_history_resumes_the_chat_group(hume):
    """New groups are written to history and resumed from it later."""
    conf, history = "conf", chat_history_manager.create_new_history("conf")
    first = FakeSocket({"type": "noise"}, metadata("g-9"))
    hume.sockets.append(first)
    hume.agent.set_memory_from_history(conf, history)

    await hume.agent.connect()

    assert chat_history_manager.get_metadata(conf, history)["resume_id"] == "g-9"
    hume.agent.set_memory_from_history(conf, history)
    await hume.agent._closing
    assert hume.agent._chat_group_id == "g-9"
    assert first.closed == 1
    assert hume.agent._ws is None


async def test_hume_ignores_history_of_another_agent(hume):
    """Another agent's resume id cannot be used."""
    history = chat_history_manager.create_new_history("conf")
    chat_history_manager.update_metadate(
        "conf", history, {"agent_type": "basic_memory_agent", "resume_id": "r"}
    )
    hume.agent._chat_group_id = "stale"

    hume.agent.set_memory_from_history("conf", history)

    assert hume.agent._chat_group_id is None
    hume.agent.handle_interrupt("x")


async def test_hume_reconnects_when_the_socket_is_not_open(hume):
    """The connection state is checked before reuse."""
    first = FakeSocket(metadata())
    second = FakeSocket(metadata(), *answer())
    hume.sockets.extend([first, second])
    await hume.agent.connect()
    first.state = State.CLOSED

    await collect(hume.agent.chat(ask("x")))
    await hume.agent._ensure_connection()

    assert len(hume.urls) == 2
    await hume.agent.close()


async def test_hume_disconnects_when_idle(hume):
    """An unused connection is closed after the timeout."""
    socket = FakeSocket(metadata())
    hume.sockets.append(socket)
    hume.agent.idle_timeout = 0
    await hume.agent.connect()

    hume.agent._reset_idle_timer()
    hume.agent._reset_idle_timer()
    await hume.agent._idle_timer

    assert socket.closed == 1
    hume.agent._reset_idle_timer()
    await hume.agent._idle_timer
    assert socket.closed == 1
    await hume.agent.close()


async def test_hume_without_config_id_or_greeting(hume):
    """A server that sends no greeting, or ends early, is tolerated."""
    hume.agent.config_id = None
    hume.sockets.append(FakeSocket())

    assert await collect(hume.agent.chat(ask("x"))) == []

    assert hume.urls == ["wss://api.hume.ai/v0/evi/chat?api_key=k%26y"]
    assert hume.agent._chat_group_id is None
    await hume.agent.close()


async def test_hume_sessions_are_independent(hume):
    """Each client gets its own connection and chat group."""
    hume.agent._chat_group_id = "mine"

    session = hume.agent.new_session()
    await session.close()
    await asyncio.sleep(0)

    assert session is not hume.agent
    assert session._chat_group_id is None
    assert (session.api_key, session.config_id, session.idle_timeout) == (
        "k&y",
        "cfg",
        60,
    )


# Factory


def create(choice, settings=None, configs=None, **kwargs):
    """Call the factory with the common arguments."""
    return agent_factory.AgentFactory.create_agent(
        choice, settings or {}, configs or {}, "system prompt", **kwargs
    )


def test_factory_builds_the_memory_agent_without_changing_its_config():
    """The same configuration can be used to build the agent again."""
    configs = {
        "openai_compatible_llm": {
            "base_url": "http://llm.invalid/v1",
            "llm_api_key": "test-key",
            "model": "m",
            "interrupt_method": "system",
        }
    }
    settings = {"basic_memory_agent": {"llm_provider": "openai_compatible_llm"}}

    first = create("basic_memory_agent", settings, configs, system_config={})
    second = create("basic_memory_agent", settings, configs)

    assert isinstance(first, BasicMemoryAgent)
    assert first.interrupt_method == second.interrupt_method == "system"
    assert first._use_mcpp is False


@pytest.mark.parametrize(
    ("choice", "settings", "configs", "message"),
    [
        ("basic_memory_agent", {"basic_memory_agent": None}, {}, "not specified"),
        (
            "basic_memory_agent",
            {"basic_memory_agent": {"llm_provider": "x"}},
            {"x": None},
            "Configuration not found",
        ),
        ("mem0_agent", {}, {}, "not implemented"),
        ("other", {}, {}, "Unsupported agent type"),
    ],
)
def test_factory_errors_explain_the_problem(choice, settings, configs, message):
    """Bad configuration raises a ``ValueError``."""
    with pytest.raises(ValueError, match=message):
        create(choice, settings, configs)


def test_factory_builds_hume_and_letta(tmp_path, monkeypatch):
    """Missing settings take the documented defaults."""
    monkeypatch.chdir(tmp_path)

    hume_agent = create("hume_ai_agent", {"hume_ai_agent": {"api_key": "k"}})
    letta = create("letta_agent", {"letta_agent": {"id": "a"}})

    assert (hume_agent.host, hume_agent.idle_timeout) == ("api.hume.ai", 15)
    assert letta.url == "http://localhost:8283"
    assert letta._faster_first_response is True
    assert letta._segment_method == "pysbd"
    assert isinstance(create("hume_ai_agent", {"hume_ai_agent": None}), HumeAIAgent)
    assert isinstance(
        create("letta_agent", {"letta_agent": None}), letta_agent.LettaAgent
    )
