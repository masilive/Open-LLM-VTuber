"""Group conversations, conversation triggers and interrupts."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.open_llm_vtuber import chat_history_manager
from src.open_llm_vtuber.agent.output_types import Actions, DisplayText, SentenceOutput
from src.open_llm_vtuber.chat_group import ChatGroupManager, broadcast_to_group
from src.open_llm_vtuber.conversations import conversation_handler as handler
from src.open_llm_vtuber.conversations import group_conversation as group
from src.open_llm_vtuber.conversations.types import GroupConversationState
from src.open_llm_vtuber.message_handler import message_handler

UIDS = ["a", "b"]
NAMES = {"a": "Ann", "b": "Bob", "c": "Cat"}


def sentence(text) -> SentenceOutput:
    """Build a sentence that is delivered without synthesis."""
    return SentenceOutput(
        display_text=DisplayText(text=text), tts_text="", actions=Actions()
    )


class Agent:
    """Reply with scripted turns, recording what it was told."""

    def __init__(self, name, *turns):
        """Initialize with one list of items per turn."""
        self.name = name
        self.turns = list(turns)
        self.inputs = []
        self.heard = []
        self.interrupts = []
        self.group = None
        self.last_response_failed = False
        self.blocked = None

    def start_group_conversation(self, human_name, ai_participants):
        """Record the participants."""
        self.group = ai_participants

    def observe_user_message(self, text):
        """Record what the human said."""
        self.heard.append(text)

    def handle_interrupt(self, heard_response):
        """Record an interrupt."""
        self.interrupts.append(heard_response)

    async def chat(self, batch_input):
        """Stream the next turn, then optionally block."""
        self.inputs.append(batch_input)
        number = len(self.inputs)
        default = [sentence(f"{self.name} {number}.")]
        for item in self.turns.pop(0) if self.turns else default:
            if isinstance(item, BaseException):
                raise item
            yield item
        if self.blocked:
            self.blocked.set()
            await asyncio.Event().wait()


class Room:
    """Connected clients with real history and group bookkeeping."""

    def __init__(self, uids=UIDS):
        """Connect the clients."""
        self.contexts, self.connections, self.inbox = {}, {}, {}
        self.histories = {}
        self.manager = ChatGroupManager()
        for uid in uids:
            self.connect(uid)

    def connect(self, uid):
        """Add one client."""
        conf = f"conf-{uid}"
        self.histories[uid] = chat_history_manager.create_new_history(conf)
        self.inbox[uid] = []
        self.manager.client_group_map[uid] = ""
        self.contexts[uid] = SimpleNamespace(
            asr_engine=None,
            agent_engine=Agent(NAMES[uid]),
            live2d_model=None,
            tts_engine=None,
            translate_engine=None,
            history_uid=self.histories[uid],
            system_config=SimpleNamespace(tool_prompts={}),
            character_config=SimpleNamespace(
                human_name="Human",
                character_name=NAMES[uid],
                avatar="",
                conf_uid=conf,
            ),
        )

        async def send_text(raw, uid=uid):
            message = json.loads(raw)
            self.inbox[uid].append(message)
            if message["type"] == "backend-synth-complete":
                asyncio.get_running_loop().call_soon(
                    message_handler.handle_message,
                    uid,
                    {"type": "frontend-playback-complete"},
                )

        self.connections[uid] = SimpleNamespace(send_text=send_text)

    async def broadcast(self, members, message, exclude_uid=None):
        """Use the server's broadcast."""
        await broadcast_to_group(members, message, self.connections, exclude_uid)

    def agent(self, uid) -> Agent:
        """Return a client's agent."""
        return self.contexts[uid].agent_engine

    def history(self, uid):
        """Read a client's history."""
        return [
            (m["role"], m.get("name"), m["content"])
            for m in chat_history_manager.get_history(
                f"conf-{uid}", self.histories[uid]
            )
        ]

    def types(self, uid):
        """List the message types a client received."""
        return [
            m["text"] if m["type"] == "control" else m["type"] for m in self.inbox[uid]
        ]


@pytest.fixture
def room(tmp_path, monkeypatch) -> Room:
    """Two connected clients working in a temporary directory."""
    monkeypatch.chdir(tmp_path)
    return Room()


def stop_after(turns, members=UIDS):
    """Report the group as dissolved after a number of turns."""
    remaining = [turns]

    def get_members():
        remaining[0] -= 1
        return list(members) if remaining[0] >= 0 else []

    return get_members


async def run_group(room, turns, user_input="hi", uids=UIDS, **kwargs):
    """Run a group conversation that ends after ``turns`` turns."""
    kwargs.setdefault("get_members", stop_after(turns, uids))
    await asyncio.wait_for(
        group.process_group_conversation(
            client_contexts=room.contexts,
            client_connections=room.connections,
            broadcast_func=room.broadcast,
            group_members=list(uids),
            initiator_client_uid=uids[0],
            user_input=user_input,
            group_id="group_x",
            **kwargs,
        ),
        10,
    )


async def test_members_take_turns_and_hear_each_other(room):
    """Each member receives what was said since its last turn."""
    await run_group(room, 3)

    ann, bob = room.agent("a"), room.agent("b")
    assert [i.texts[0].content for i in ann.inputs] == ["Human: hi", "Bob: Bob 1."]
    assert bob.inputs[0].texts[0].content == "Human: hi\nAnn: Ann 1."
    assert ann.group == ["Bob"] and bob.group == ["Ann"]
    assert room.history("a") == room.history("b")
    assert room.history("a")[:2] == [
        ("human", "Human", "hi"),
        ("ai", "Ann", "Ann 1."),
    ]
    assert GroupConversationState.get_state("group_x") is None
    for uid in UIDS:
        assert room.types(uid)[-1] == "conversation-chain-end"
        assert room.types(uid).count("audio") >= 1
    assert room.types("a").count("backend-synth-complete") == 2


async def test_only_the_first_responder_sees_the_metadata(room):
    """A proactive prompt is flagged once and not written to history."""
    metadata = {"skip_history": True, "proactive_speak": True}

    await run_group(room, 2, metadata=metadata)

    assert room.agent("a").inputs[0].metadata == metadata
    assert room.agent("b").inputs[0].metadata is None
    assert [entry[0] for entry in room.history("a")] == ["ai", "ai"]


async def test_voice_input_is_shared_with_the_other_members(room):
    """Only members other than the speaker get the transcription broadcast."""

    class ASR:
        async def async_transcribe_np(self, audio):
            return "spoken words"

    room.contexts["a"].asr_engine = ASR()

    await run_group(room, 0, np.zeros(2, dtype=np.float32))

    for uid in UIDS:
        assert room.types(uid).count("user-input-transcription") == 1


async def test_disconnected_members_leave_the_conversation(room):
    """A member that disconnects is skipped and stores nothing more."""
    room.connect("c")
    uids = ["a", "b", "c"]
    calls = []

    def get_members():
        calls.append(1)
        if len(calls) == 2:
            del room.contexts["b"]
        return uids if len(calls) <= 3 else []

    await run_group(room, 0, uids=uids, get_members=get_members)

    assert len(room.agent("a").inputs) == 2
    assert len(room.agent("c").inputs) == 1
    assert "b" not in room.contexts


async def test_group_follows_the_live_member_collection(room):
    """Without a callback the given collection is read before every turn."""
    members = set(UIDS)
    room.agent("a").turns = [[sentence("bye.")]]

    async def leave(members_, message, exclude_uid=None):
        if message.get("type") == "force-new-message":
            members.discard("b")

    await asyncio.wait_for(
        group.process_group_conversation(
            client_contexts=room.contexts,
            client_connections=room.connections,
            broadcast_func=leave,
            group_members=members,
            initiator_client_uid="a",
            user_input="hi",
        ),
        10,
    )

    assert len(room.agent("a").inputs) + len(room.agent("b").inputs) == 1


@pytest.mark.parametrize("problem", ["raises", "error-reply", "silent"])
async def test_repeated_failures_stop_the_conversation(room, problem):
    """A broken backend must not make the group loop forever."""
    for uid in UIDS:
        agent = room.agent(uid)
        if problem == "raises":
            agent.turns = [[OSError("secret path")]] * 9
        elif problem == "silent":
            agent.turns = [[]] * 9
        else:
            agent.last_response_failed = True

    await run_group(room, 99)

    turns = sum(len(room.agent(uid).inputs) for uid in UIDS)
    assert turns == group.MAX_CONSECUTIVE_FAILURES
    assert "secret path" not in json.dumps(room.inbox)
    assert any(
        "stopped" in m.get("message", "")
        for m in room.inbox["b"]
        if m["type"] == "error"
    )
    assert [entry[0] for entry in room.history("a")] == ["human"]


async def test_a_crashed_turn_drops_that_member(room):
    """An error that escapes a turn is reported and the others continue."""
    room.connect("c")
    uids = ["a", "b", "c"]

    async def closed_socket(raw):
        raise ConnectionError("closed")

    room.connections["b"].send_text = closed_socket
    room.agent("b").turns = [[OSError("boom")]]

    await run_group(room, 5, uids=uids)

    assert len(room.agent("a").inputs) == 2
    assert len(room.agent("b").inputs) == 1
    assert len(room.agent("c").inputs) == 2
    assert "error" in room.types("a")


async def test_member_disconnecting_during_a_turn(room):
    """Replies are not stored for a client that left while they were made."""
    room.connect("c")
    uids = ["a", "b", "c"]

    async def chat(batch_input):
        del room.contexts["b"]
        yield sentence("reply.")

    room.agent("a").chat = chat

    await run_group(room, 1, uids=uids)

    assert ("ai", "Ann", "reply.") in room.history("c")
    assert ("ai", "Ann", "reply.") not in room.history("b")


async def test_empty_group_input_is_ignored(room):
    """Silence starts no AI chatter."""
    await run_group(room, 5, "   ")

    assert room.agent("a").inputs == []
    assert room.history("a") == []
    assert room.types("b")[-1] == "conversation-chain-end"


async def test_fatal_group_error_is_reported_and_raised(room):
    """The group is told that the conversation ended."""

    class ASR:
        async def async_transcribe_np(self, audio):
            raise ValueError("secret detail")

    room.contexts["a"].asr_engine = ASR()

    with pytest.raises(ValueError):
        await run_group(room, 1, np.zeros(1, dtype=np.float32))

    assert room.types("b") == ["error", "conversation-chain-end"]
    assert "secret detail" not in json.dumps(room.inbox)


async def test_initiator_that_already_left(room):
    """Without the initiator's context the input cannot be processed."""
    del room.contexts["a"]

    with pytest.raises(AttributeError):
        await run_group(room, 1)


def test_contexts_for_all_clients_and_agents_without_group_support(room):
    """Agents without a group hook are skipped."""
    room.contexts["b"].agent_engine = SimpleNamespace()

    group.init_group_conversation_contexts(room.contexts)

    assert room.agent("a").group == ["Bob"]


async def test_group_tool_status_and_unexpected_items(room):
    """Tool updates reach the whole group under the speaker's name."""
    context = room.contexts["a"]
    status = {"type": "tool_call_status", "status": "running"}
    context.agent_engine.turns = [[status, {"type": "other"}], [dict(status)]]

    response = await group.process_member_response(
        context, None, None, None, room.broadcast, UIDS
    )
    alone = await group.process_member_response(context, None, None, None)

    assert response == alone == ("", False)
    assert [m["name"] for m in room.inbox["b"]] == ["Ann"]


# Triggers and interrupts


class Server:
    """The state the WebSocket handler passes to conversation triggers."""

    def __init__(self, room):
        """Initialize around a room."""
        self.room = room
        self.tasks = {}
        self.buffers = {}

    async def trigger(self, msg_type="text-input", uid="a", **data):
        """Send one trigger like the WebSocket handler does."""
        await handler.handle_conversation_trigger(
            msg_type=msg_type,
            data=data,
            client_uid=uid,
            context=self.room.contexts[uid],
            websocket=self.room.connections[uid],
            client_contexts=self.room.contexts,
            client_connections=self.room.connections,
            chat_group_manager=self.room.manager,
            received_data_buffers=self.buffers,
            current_conversation_tasks=self.tasks,
            broadcast_to_group=self.room.broadcast,
        )

    async def interrupt(self, heard="", uid="a"):
        """Interrupt an individual conversation."""
        await handler.handle_individual_interrupt(
            uid, self.tasks, self.room.contexts[uid], heard
        )

    async def group_interrupt(self, group_id, heard):
        """Interrupt a group conversation."""
        await handler.handle_group_interrupt(
            group_id,
            heard,
            self.tasks,
            self.room.manager,
            self.room.contexts,
            self.room.broadcast,
        )

    def form_group(self) -> str:
        """Put both clients in one group."""
        self.room.manager.add_client_to_group("a", "b")
        return self.room.manager.get_client_group("a").group_id


@pytest.fixture
async def server(room):
    """Provide trigger state and cancel leftover tasks."""
    server = Server(room)
    yield server
    for task in server.tasks.values():
        task.cancel()
    await asyncio.gather(*server.tasks.values(), return_exceptions=True)


async def start(server, uid="a", **data):
    """Trigger a conversation and wait until an agent is generating."""
    agents = [context.agent_engine for context in server.room.contexts.values()]
    for agent in agents:
        agent.blocked = asyncio.Event()
    await server.trigger(uid=uid, **data)
    # Group members speak in no particular order.
    waiters = [asyncio.create_task(agent.blocked.wait()) for agent in agents]
    done, pending = await asyncio.wait(
        waiters, timeout=5, return_when=asyncio.FIRST_COMPLETED
    )
    for waiter in pending:
        waiter.cancel()
    assert done, "no agent started generating"


async def test_new_input_replaces_the_running_reply(server, room):
    """Two replies for one client never run at once."""
    await start(server, text="first")
    first = server.tasks["a"]

    await start(server, text="second")

    assert first.cancelled()
    assert not server.tasks["a"].done()


async def test_proactive_signal_never_cuts_off_a_reply(server, room):
    """The signal is dropped while the client is busy."""
    await start(server, text="first")
    first = server.tasks["a"]
    sent = len(room.inbox["a"])

    await server.trigger("ai-speak-signal")

    assert server.tasks["a"] is first and not first.done()
    assert len(room.inbox["a"]) == sent


@pytest.mark.parametrize(
    ("prompts", "expected"),
    [
        ({"proactive_speak_prompt": "proactive_speak_prompt"}, None),
        ({}, "Please say something."),
        ({"proactive_speak_prompt": "no_such_file"}, "Please say something."),
    ],
)
async def test_proactive_prompt_selection(server, room, prompts, expected):
    """The configured prompt is used, with a fallback."""
    room.contexts["a"].system_config.tool_prompts = prompts

    await server.trigger("ai-speak-signal")
    await asyncio.wait_for(server.tasks["a"], 5)

    [batch] = room.agent("a").inputs
    content = batch.texts[0].content
    assert content == expected if expected else content != "Please say something."
    assert batch.metadata["skip_memory"] is True
    assert room.history("a") == [("ai", "Ann", "Ann 1.")]


async def test_voice_trigger_consumes_the_audio_buffer(server, room):
    """``mic-audio-end`` takes the buffered samples."""

    class ASR:
        async def async_transcribe_np(self, audio):
            return f"heard {len(audio)}"

    room.contexts["a"].asr_engine = ASR()
    server.buffers["a"] = SimpleNamespace(consume=lambda: np.zeros(4, np.float32))

    await server.trigger("mic-audio-end")
    await asyncio.wait_for(server.tasks["a"], 5)

    assert room.agent("a").inputs[0].texts[0].content == "heard 4"


async def test_group_input_is_ignored_while_the_group_is_talking(server, room):
    """A second input does not start a parallel group conversation."""
    group_id = server.form_group()
    await start(server, text="first")
    first = server.tasks[group_id]

    await server.trigger(uid="b", text="second")
    await server.trigger("ai-speak-signal", uid="b")

    assert server.tasks[group_id] is first and not first.done()
    assert sum(len(room.agent(uid).inputs) for uid in UIDS) == 1


async def test_group_conversation_ends_when_the_group_dissolves(server, room):
    """Removing a member stops the AI-to-AI loop."""
    group_id = server.form_group()

    async def leave(members, message, exclude_uid=None):
        if message.get("type") == "force-new-message":
            room.manager.remove_client_from_group("b", "b")

    server.room.broadcast = leave

    await server.trigger(text="hi")
    await asyncio.wait_for(server.tasks[group_id], 10)

    assert sum(len(room.agent(uid).inputs) for uid in UIDS) == 1


@pytest.mark.parametrize("heard", ["I was say", ""])
async def test_individual_interrupt(server, room, heard):
    """The running reply stops and what was heard is recorded."""
    await start(server, text="question")

    await server.interrupt(heard)

    assert server.tasks["a"].cancelled()
    assert room.agent("a").interrupts == [heard]
    expected = [("human", "Human", "question")]
    if heard:
        expected.append(("ai", "Ann", heard))
    expected.append(("system", None, "[Interrupted by user]"))
    assert room.history("a") == expected


async def test_interrupt_with_nothing_running_changes_nothing(server, room):
    """A late interrupt must not rewrite a finished reply."""
    await server.interrupt("x")
    await server.trigger(text="q")
    await asyncio.wait_for(server.tasks["a"], 5)
    before = room.history("a")

    await server.interrupt("x")

    assert room.agent("a").interrupts == []
    assert room.history("a") == before


async def test_interrupt_survives_agent_errors_without_history(server, room):
    """A failing agent hook is logged; no history means nothing stored."""
    await start(server, text="q")

    def fail(heard_response):
        raise RuntimeError("nope")

    room.agent("a").handle_interrupt = fail
    room.contexts["a"].history_uid = ""

    await server.interrupt("x")

    assert server.tasks["a"].cancelled()


async def test_group_interrupt_credits_the_speaker(server, room):
    """Only the speaker's memory gets the heard words."""
    group_id = server.form_group()
    order = []
    for uid in UIDS:
        room.agent(uid).handle_interrupt = lambda heard, uid=uid: order.append(
            (uid, heard)
        )
    room.agent("a").turns = [[sentence("one.")]]
    agent = room.agent("b")
    agent.blocked = asyncio.Event()
    await server.trigger(text="hi")
    await asyncio.wait_for(agent.blocked.wait(), 5)

    await server.group_interrupt(group_id, "Bob was")

    assert order == [("b", "Bob was"), ("a", "")]
    assert group_id not in server.tasks
    assert GroupConversationState.get_state(group_id) is None
    for uid in UIDS:
        assert room.history(uid)[-2:] == [
            ("ai", "Bob", "Bob was"),
            ("system", None, "[Interrupted by user]"),
        ]
        assert room.types(uid)[-1] == "interrupt-signal"


async def test_group_interrupt_without_speaker_or_context(server, room):
    """The first member stands in; missing and failing members are skipped."""
    room.connect("c")
    group_id = server.form_group()
    room.manager.add_client_to_group("a", "c")
    server.tasks[group_id] = asyncio.create_task(asyncio.sleep(30))
    members = list(room.manager.get_group_by_id(group_id).members)
    departed, failing = members[1], members[2]
    del room.contexts[departed]

    def fail(heard_response):
        raise RuntimeError("nope")

    room.agent(failing).handle_interrupt = fail

    await server.group_interrupt(group_id, "words")

    speaker = NAMES[members[0]]
    assert room.agent(members[0]).interrupts == ["words"]
    assert ("ai", speaker, "words") in room.history(members[0])
    assert room.history(failing) == []


async def test_group_interrupt_of_a_dissolved_group(server, room):
    """The task is still cancelled when the group is gone."""
    task = asyncio.create_task(asyncio.sleep(30))
    server.tasks["gone"] = task

    await server.group_interrupt("gone", "x")
    await server.group_interrupt("gone", "x")

    assert task.cancelled()
    assert server.tasks == {}
    assert room.agent("a").interrupts == []


@pytest.mark.parametrize(
    "metadata, heard", [(None, ["yes"]), ({"proactive_speak": True}, [])]
)
async def test_group_approvals_come_only_from_the_sender(room, metadata, heard):
    await run_group(room, 2, user_input="yes", metadata=metadata)

    first, *others = [room.contexts[uid].agent_engine for uid in UIDS]
    assert first.heard == heard
    assert all(agent.heard == [] for agent in others)


async def test_group_approval_request_goes_only_to_the_owner(room):
    context = room.contexts["a"]
    status = {
        "type": "tool_call_status",
        "status": "error",
        "approval_request": "weather {}",
    }
    context.agent_engine.turns = [[status]]
    tts_manager = group.TTSTaskManager()

    await group.process_member_response(
        context,
        None,
        room.connections["a"].send_text,
        tts_manager,
        room.broadcast,
        UIDS,
    )
    await tts_manager.wait_for_delivery()

    shown = [m for m in room.inbox["a"] if m["type"] == "audio"]
    assert "weather {}" in shown[0]["display_text"]["text"]
    assert all(m["type"] != "audio" for m in room.inbox["b"])
