"""Behaviour of BasicMemoryAgent: sessions, memory, interrupts and tool loops."""

import json
from types import SimpleNamespace

import pytest

from src.open_llm_vtuber import chat_history_manager
from src.open_llm_vtuber.agent.agents import basic_memory_agent as module
from src.open_llm_vtuber.agent.agents.agent_interface import AgentInterface
from src.open_llm_vtuber.agent.agents.basic_memory_agent import (
    MAX_TOOL_ROUNDS,
    BasicMemoryAgent,
)
from src.open_llm_vtuber.agent.input_types import (
    BatchInput,
    ImageData,
    ImageSource,
    TextData,
    TextSource,
)
from src.open_llm_vtuber.agent.output_types import SentenceOutput
from src.open_llm_vtuber.agent.stateless_llm.claude_llm import AsyncLLM as ClaudeLLM
from src.open_llm_vtuber.agent.stateless_llm.openai_compatible_llm import (
    AsyncLLM as OpenAILLM,
)
from src.open_llm_vtuber.agent.stateless_llm.stateless_llm_interface import (
    LLMErrorMessage,
    StatelessLLMInterface,
)
from src.open_llm_vtuber.mcpp.tool_executor import ToolExecutor
from src.open_llm_vtuber.mcpp.tool_manager import ToolManager
from src.open_llm_vtuber.mcpp.types import (
    FormattedTool,
    ToolCallFunctionObject,
    ToolCallObject,
)

NO_TOOLS = "__API_NOT_SUPPORT_TOOLS__"


class Script:
    """Replay one scripted list of events per LLM request.

    The last reply is repeated once the script runs out.
    """

    def __init__(self, *replies):
        """Initialize with the replies in order."""
        self.replies = list(replies)
        self.requests = []
        self.closed = 0

    async def chat_completion(self, messages, system=None, tools=None):
        """Record the request and stream the next reply."""
        self.requests.append(
            SimpleNamespace(messages=list(messages), system=system, tools=tools)
        )
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        for event in reply:
            yield event


class PlainLLM(Script, StatelessLLMInterface):
    """An LLM with no tool calling API."""


class OpenAIScript(Script, OpenAILLM):
    """Scripted LLM recognised as OpenAI compatible."""

    support_tools = True

    async def close(self):
        """Count closes."""
        self.closed += 1


class ClaudeScript(Script, ClaudeLLM):
    """Scripted LLM recognised as Claude."""

    async def aclose(self):
        """Count closes."""
        self.closed += 1


class FakeMCP:
    """Answer every tool call without a server process."""

    def __init__(self):
        """Initialize the call log."""
        self.calls = []

    async def call_tool(self, server_name, tool_name, tool_args):
        """Return a fixed result."""
        self.calls.append((tool_name, tool_args))
        return {"content_items": [{"type": "text", "text": "sunny"}]}


def tools() -> tuple[ToolManager, ToolExecutor, FakeMCP]:
    """Build a real manager and executor for one weather tool."""
    manager = ToolManager(
        [{"type": "function", "function": {"name": "weather"}}],
        [{"name": "weather"}],
        {"weather": FormattedTool({}, "server")},
    )
    client = FakeMCP()
    return manager, ToolExecutor(client, manager), client


def make_agent(llm, **kwargs) -> BasicMemoryAgent:
    """Build an agent with deterministic sentence splitting."""
    kwargs.setdefault("segment_method", "regex")
    kwargs.setdefault("faster_first_response", False)
    return BasicMemoryAgent(llm=llm, system="Be kind.", live2d_model=None, **kwargs)


def make_tool_agent(llm, **kwargs):
    """Build an agent with MCP enabled."""
    manager, executor, client = tools()
    agent = make_agent(
        llm, use_mcpp=True, tool_manager=manager, tool_executor=executor, **kwargs
    )
    return agent, client


def ask(text="hello", images=None, metadata=None) -> BatchInput:
    """Build a text input."""
    return BatchInput(
        texts=[TextData(source=TextSource.INPUT, content=text)],
        images=images,
        metadata=metadata,
    )


async def reply(agent, batch=None) -> tuple[str, list]:
    """Run one turn and return the spoken text and the tool statuses."""
    text, statuses = [], []
    async for output in agent.chat(batch or ask()):
        if isinstance(output, SentenceOutput):
            text.append(output.display_text.text)
        else:
            statuses.append(output)
    return " ".join(text), statuses


def memory(agent) -> list[tuple[str, str]]:
    """Summarise the agent's memory."""
    return [(m["role"], m["content"]) for m in agent._memory]


def call(call_id="c1", arguments='{"city": "Oslo"}') -> ToolCallObject:
    """Build an OpenAI tool call."""
    return ToolCallObject(
        id=call_id,
        function=ToolCallFunctionObject(name="weather", arguments=arguments),
    )


def claude_call(call_id="t1") -> dict:
    """Build a Claude tool-use event."""
    return {
        "type": "tool_use_complete",
        "data": {"id": call_id, "name": "weather", "input": {"city": "Oslo"}},
    }


def text_delta(text) -> dict:
    """Build a Claude text event."""
    return {"type": "text_delta", "text": text}


# Sessions


async def test_sessions_have_separate_memory_and_share_the_llm():
    """What one client says never appears in another client's requests."""
    llm = OpenAIScript(["Fine."])
    template = make_agent(llm)
    first, second = template.new_session(), template.new_session()

    await reply(first, ask("my secret"))
    await reply(second, ask("hi"))

    assert "my secret" not in json.dumps(llm.requests[1].messages)
    assert memory(template) == []
    assert memory(first) == [("user", "my secret"), ("assistant", "Fine.")]
    assert memory(second) == [("user", "hi"), ("assistant", "Fine.")]
    assert first._json_detector is not second._json_detector
    assert llm.requests[0].system == llm.requests[1].system
    assert llm.requests[0].system.count("[interrupted by user]") == 1


async def test_only_the_owner_closes_the_llm():
    """Closing a session leaves the shared client usable."""
    llm = OpenAIScript(["Fine."])
    template = make_agent(llm)
    session = template.new_session()

    await session.close()
    await session.new_session().close()
    assert llm.closed == 0

    await template.close()
    assert llm.closed == 1


async def test_close_uses_aclose_or_does_nothing():
    """Clients expose ``close``, ``aclose`` or neither."""
    claude = ClaudeScript([])
    await make_agent(claude).close()
    await make_agent(PlainLLM([])).close()

    assert claude.closed == 1


def test_sessions_get_their_own_tools_or_inherit():
    """Each session can be bound to its own MCP client."""
    agent, _ = make_tool_agent(OpenAIScript([]))
    manager, executor, _ = tools()

    own = agent.new_session(tool_manager=manager, tool_executor=executor)
    inherited = agent.new_session()

    assert own._tool_executor is executor
    assert own._tool_manager is manager
    assert inherited._tool_executor is agent._tool_executor


def test_base_agent_shares_itself_and_ignores_tools():
    """Agents without local state keep the interface defaults."""

    class Minimal(AgentInterface):
        async def chat(self, input_data):
            yield await AgentInterface.chat(self, input_data)

        def handle_interrupt(self, heard_response):
            AgentInterface.handle_interrupt(self, heard_response)

        def set_memory_from_history(self, conf_uid, history_uid):
            AgentInterface.set_memory_from_history(self, conf_uid, history_uid)

    agent = Minimal()

    assert agent.new_session(tool_manager=1, tool_executor=2) is agent
    agent.bind_tools(None, None)
    assert agent.last_response_failed is False
    agent.handle_interrupt("x")
    agent.set_memory_from_history("c", "h")


async def test_base_agent_chat_is_abstract():
    """Calling the base ``chat`` is an error."""

    class Minimal(AgentInterface):
        async def chat(self, input_data):
            yield await AgentInterface.chat(self, input_data)

        handle_interrupt = set_memory_from_history = None

    with pytest.raises(ValueError, match="No chat function set"):
        await anext(Minimal().chat(ask()))


def test_missing_and_unexpected_tool_components_only_warn():
    """Inconsistent MCP wiring does not stop the agent from starting."""
    manager, executor, _ = tools()

    assert make_agent(PlainLLM([]), use_mcpp=True)._tool_executor is None
    assert make_agent(PlainLLM([]), tool_manager=manager)._tool_manager is manager
    agent = make_agent(PlainLLM([]), tool_executor=executor, interrupt_method="system")
    assert "[interrupted by user]" not in agent._system


# Plain chat and memory


async def test_plain_chat_records_only_real_text():
    """Non-text events are ignored; Claude-style deltas are accepted."""
    llm = PlainLLM(
        [text_delta("Hi "), {"type": "message_stop"}, "there.", 5, "", text_delta("")]
    )
    agent = make_agent(llm)

    spoken, _ = await reply(agent)

    assert spoken == "Hi there."
    assert memory(agent) == [("user", "hello"), ("assistant", "Hi there.")]


async def test_provider_errors_are_shown_but_not_remembered():
    """The model never sees its provider's error text as its own words."""
    llm = OpenAIScript([LLMErrorMessage("Error calling the chat endpoint.")], ["Ok."])
    agent = make_agent(llm)

    spoken, _ = await reply(agent)

    assert "Error calling" in spoken
    assert agent.last_response_failed is True
    assert memory(agent) == [("user", "hello")]

    await reply(agent, ask("again"))
    assert agent.last_response_failed is False


async def test_images_and_clipboard_input():
    """Valid images are sent; memory keeps only the text."""
    llm = OpenAIScript(["Ok."])
    agent = make_agent(llm)
    good = ImageData(ImageSource.CAMERA, "data:image/png;base64,AA==", "image/png")
    bad = ImageData(ImageSource.SCREEN, "http://x", "image/png")
    batch = BatchInput(
        texts=[
            TextData(TextSource.INPUT, "look"),
            TextData(TextSource.CLIPBOARD, "copied"),
            TextData("other", "ignored"),
        ],
        images=[good, bad],
    )

    await reply(agent, batch)

    content = llm.requests[0].messages[0]["content"]
    assert [item["type"] for item in content] == ["text", "image_url"]
    assert "clipboard: copied" in content[0]["text"]
    assert "[User has also provided images]" in content[0]["text"]
    assert "ignored" not in content[0]["text"]
    assert memory(agent)[0][1] == content[0]["text"]


async def test_image_only_and_empty_inputs():
    """An image without text is announced; an empty input adds nothing."""
    agent = make_agent(OpenAIScript(["Ok."]))
    image = ImageData(ImageSource.UPLOAD, "data:image/png;base64,AA==", "image/png")
    broken = ImageData(ImageSource.UPLOAD, "nope", "image/png")

    with_image = agent._to_messages(BatchInput(texts=[], images=[image]))
    assert [item["type"] for item in with_image[-1]["content"]] == [
        "text",
        "image_url",
    ]
    assert memory(agent) == [("user", "[User has also provided images]")]

    broken_only = agent._to_messages(BatchInput(texts=[], images=[broken]))
    assert [item["type"] for item in broken_only[-1]["content"]] == ["text"]

    assert agent._to_messages(BatchInput(texts=[])) == agent._memory


async def test_proactive_prompt_is_not_remembered():
    """``skip_memory`` inputs are sent to the model but not stored."""
    llm = OpenAIScript(["Hello."])
    agent = make_agent(llm)

    await reply(agent, ask("speak up", metadata={"skip_memory": True}))

    assert llm.requests[0].messages[-1]["content"][0]["text"] == "speak up"
    assert memory(agent) == [("assistant", "Hello.")]


def test_repeated_and_empty_messages_are_not_stored():
    """Duplicates and empty replies are dropped."""
    agent = make_agent(PlainLLM([]))

    agent._add_message("a", "user")
    agent._add_message("a", "user")
    agent._add_message("", "assistant")

    assert memory(agent) == [("user", "a")]


async def test_memory_is_capped_and_starts_with_the_user(monkeypatch):
    """The oldest messages are dropped beyond the safety limit."""
    monkeypatch.setattr(module, "MAX_MEMORY_MESSAGES", 4)
    agent = make_agent(OpenAIScript(["One."], ["Two."], ["Three."]))

    for text in ("a", "b", "c"):
        await reply(agent, ask(text))

    assert memory(agent) == [
        ("user", "b"),
        ("assistant", "Two."),
        ("user", "c"),
        ("assistant", "Three."),
    ]
    agent._add_message("d", "user")
    assert memory(agent)[0] == ("user", "c")


@pytest.mark.parametrize("method", ["user", "system"])
def test_history_is_loaded_with_the_right_roles(tmp_path, monkeypatch, method):
    """Interrupt markers in history are never attributed to the AI."""
    monkeypatch.chdir(tmp_path)
    history = chat_history_manager.create_new_history("conf")
    for role, content in (
        ("human", "question"),
        ("ai", "answer"),
        ("system", "[Interrupted by user]"),
    ):
        chat_history_manager.store_message("conf", history, role, content)
    agent = make_agent(PlainLLM([]), interrupt_method=method)

    agent.set_memory_from_history("conf", history)

    assert memory(agent) == [
        ("user", "question"),
        ("assistant", "answer"),
        (method, "[Interrupted by user]"),
    ]


def test_invalid_history_entries_are_skipped(monkeypatch):
    """Entries without usable text are not loaded."""
    monkeypatch.setattr(
        module,
        "get_history",
        lambda *ids: [{"role": "human", "content": ""}, {"role": "ai", "content": 3}],
    )
    agent = make_agent(PlainLLM([]))

    agent.set_memory_from_history("c", "h")

    assert agent._memory == []


# Interrupts


async def test_interrupt_replaces_the_current_reply_with_what_was_heard():
    """Only the part the user heard stays in memory."""
    agent = make_agent(OpenAIScript(["First. Second."]))
    await reply(agent)

    agent.handle_interrupt("First.")
    agent.handle_interrupt("ignored second call")

    assert memory(agent) == [
        ("user", "hello"),
        ("assistant", "First...."),
        ("user", "[Interrupted by user]"),
    ]


async def test_interrupt_with_nothing_heard_keeps_the_reply():
    """An empty report must not erase an earlier reply."""
    agent = make_agent(OpenAIScript(["Answer."]), interrupt_method="system")
    await reply(agent)

    agent.handle_interrupt("")

    assert memory(agent)[1:] == [
        ("assistant", "Answer."),
        ("system", "[Interrupted by user]"),
    ]


async def test_interrupt_before_the_reply_is_stored():
    """An interrupted stream leaves the heard part, not the previous answer."""
    agent = make_agent(OpenAIScript(["Old."], ["New reply. More."]))
    await reply(agent, ask("one"))
    stream = agent.chat(ask("two"))
    await anext(stream)
    await stream.aclose()

    agent.handle_interrupt("New")

    assert memory(agent)[1] == ("assistant", "Old.")
    assert memory(agent)[2:] == [
        ("user", "two"),
        ("assistant", "New..."),
        ("user", "[Interrupted by user]"),
    ]


async def test_interrupt_collapses_a_reply_made_of_several_messages():
    """Text before and after a tool call counts as one reply."""
    agent, _ = make_tool_agent(OpenAIScript(["Checking.", [call()]], ["Sunny."]))
    await reply(agent)

    agent.handle_interrupt("Checking.")

    assert memory(agent)[1:] == [
        ("assistant", "Checking...."),
        ("user", "[Interrupted by user]"),
    ]


# Group prompt


def group_agent(tool_prompts) -> BasicMemoryAgent:
    """Build an agent with the given tool prompts."""
    return make_agent(PlainLLM([]), tool_prompts=tool_prompts)


def test_group_prompt_replaces_the_previous_one():
    """Joining a group again does not stack prompts."""
    agent = group_agent({"group_conversation_prompt": "group_conversation_prompt"})

    agent.start_group_conversation("Human", ["Ann"])
    agent.start_group_conversation("Human", ["Bob", "Cat"])

    assert len(agent._memory) == 1
    assert "Bob, Cat" in agent._memory[0]["content"]


@pytest.mark.parametrize(
    "tool_prompts",
    [
        {},
        {"other": "x"},
        {"group_conversation_prompt": "no_such_prompt_file"},
    ],
)
def test_group_prompt_problems_leave_memory_alone(tool_prompts):
    """A missing configuration or file is not fatal."""
    agent = group_agent(tool_prompts)

    agent.start_group_conversation("Human", ["Ann"])

    assert agent._memory == []


@pytest.mark.parametrize(
    "outcome", ["{unknown_key}", PermissionError("locked")], ids=["key", "other"]
)
def test_group_prompt_bad_content(monkeypatch, outcome):
    """A bad template or unreadable file is logged."""

    def load_util(name):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(module.prompt_loader, "load_util", load_util)
    agent = group_agent({"group_conversation_prompt": "x"})

    agent.start_group_conversation("Human", [])

    assert agent._memory == []


# OpenAI tool loop


async def test_openai_tool_round_trip():
    """The tool result goes back to the model along with its own request."""
    llm = OpenAIScript(["Let me check.", [call()]], ["It is sunny."])
    agent, client = make_tool_agent(llm)

    spoken, statuses = await reply(agent)

    assert spoken == "Let me check. It is sunny."
    assert [s["status"] for s in statuses] == ["running", "completed"]
    assert client.calls == [("weather", {"city": "Oslo"})]
    assistant, result = llm.requests[1].messages[-2:]
    assert assistant["content"] == "Let me check."
    assert assistant["tool_calls"][0]["id"] == "c1"
    assert result == {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
    assert llm.requests[0].tools == agent._formatted_tools_openai


async def test_openai_tool_rounds_are_limited():
    """A model that keeps calling tools is stopped."""
    llm = OpenAIScript([[call()]])
    agent, client = make_tool_agent(llm)

    spoken, _ = await reply(agent)

    assert len(client.calls) == MAX_TOOL_ROUNDS
    assert len(llm.requests) == MAX_TOOL_ROUNDS + 2
    assert "limit reached" in llm.requests[-1].messages[-1]["content"]
    assert llm.requests[-1].messages[-2]["content"] is None
    assert spoken == "[Tool call limit reached]"


async def test_openai_error_and_unknown_events():
    """Errors are flagged; unrecognised events are ignored."""
    llm = OpenAIScript([["not a tool call"], LLMErrorMessage("Error calling it.")])
    agent, _ = make_tool_agent(llm)

    spoken, _ = await reply(agent)

    assert spoken == "Error calling it."
    assert agent.last_response_failed is True
    assert memory(agent) == [("user", "hello")]


@pytest.mark.parametrize(
    "llm",
    [
        OpenAIScript([[call()]]),
        ClaudeScript([claude_call(), {"type": "message_stop"}]),
    ],
    ids=["openai", "claude"],
)
async def test_tool_request_without_an_executor(llm):
    """With no executor the turn ends instead of looping."""
    manager, _, _ = tools()
    agent = make_agent(llm, use_mcpp=True, tool_manager=manager)

    spoken, _ = await reply(agent)

    assert spoken == "[Error: ToolExecutor not configured]"
    assert len(llm.requests) == 1


class SilentExecutor(ToolExecutor):
    """Executor that produces no results for the model."""

    def format_tool_result(self, *args):
        """Drop every result."""
        return None


@pytest.mark.parametrize(
    "llm",
    [
        OpenAIScript([[call()]], ["Done."]),
        ClaudeScript([claude_call()], [text_delta("Done.")]),
    ],
    ids=["openai", "claude"],
)
async def test_tool_round_without_results(llm):
    """The model is asked again even if there is nothing to report."""
    manager, _, client = tools()
    agent = make_agent(
        llm,
        use_mcpp=True,
        tool_manager=manager,
        tool_executor=SilentExecutor(client, manager),
    )

    spoken, _ = await reply(agent)

    assert spoken == "Done."
    assert len(llm.requests) == 2


@pytest.mark.parametrize("llm_class", [OpenAIScript, ClaudeScript])
async def test_mcp_with_no_tools(llm_class):
    """An empty tool list still goes through the tool loop."""
    events = ["Hi."] if llm_class is OpenAIScript else [text_delta("Hi.")]
    llm = llm_class(events)
    manager = ToolManager()
    agent = make_agent(llm, use_mcpp=True, tool_manager=manager)

    spoken, _ = await reply(agent)

    assert spoken == "Hi."
    assert llm.requests[0].tools == []


async def test_mcp_with_an_llm_without_a_tool_api():
    """Other LLM types chat without tools."""
    llm = PlainLLM(["Hi."])
    agent, _ = make_tool_agent(llm)

    spoken, _ = await reply(agent)

    assert spoken == "Hi."
    assert llm.requests[0].tools is None


# Claude tool loop


async def test_claude_tool_round_trip():
    """Claude gets its text and tool use back with the result."""
    llm = ClaudeScript(
        [
            {"type": "message_start"},
            text_delta("Let me "),
            text_delta("look."),
            claude_call(),
            text_delta("  "),
            {"type": "message_stop"},
            text_delta("never read"),
        ],
        [text_delta("Sunny."), {"type": "message_stop"}],
    )
    agent, client = make_tool_agent(llm)

    spoken, statuses = await reply(agent)

    assert spoken == "Let me look. Sunny."
    assert [s["status"] for s in statuses] == ["running", "completed"]
    assistant, result = llm.requests[1].messages[-2:]
    assert [block["type"] for block in assistant["content"]] == ["text", "tool_use"]
    assert assistant["content"][0]["text"] == "Let me look."
    assert result["content"][0]["tool_use_id"] == "t1"
    assert client.calls == [("weather", {"city": "Oslo"})]


async def test_claude_tool_rounds_are_limited():
    """The cap also applies to Claude."""
    llm = ClaudeScript([claude_call()])
    agent, client = make_tool_agent(llm)

    spoken, _ = await reply(agent)

    assert len(client.calls) == MAX_TOOL_ROUNDS
    assert spoken == "[Tool call limit reached]"
    assert llm.requests[-1].messages[-1]["content"][0]["is_error"] is True


@pytest.mark.parametrize("partial", [[text_delta("Partial. ")], []])
async def test_claude_error_ends_the_turn(partial):
    """A provider error is reported without its details."""
    llm = ClaudeScript([*partial, {"type": "error", "message": "key sk-123 invalid"}])
    agent, _ = make_tool_agent(llm)

    spoken, _ = await reply(agent)

    assert "sk-123" not in spoken
    assert "[Error from the LLM provider." in spoken
    assert agent.last_response_failed is True
    expected = [("assistant", "Partial. ")] if partial else []
    assert memory(agent)[1:] == expected


# Prompt mode

PROMPT_CALL = '{"mcp_server": "server", "tool": "weather", "arguments": {}}'


async def test_model_without_tool_support_uses_prompt_mode():
    """Tools are described in the prompt and parsed from the reply."""
    llm = OpenAIScript(
        [NO_TOOLS], ["Looking. ", PROMPT_CALL, " never read"], ["Sunny."]
    )
    agent, client = make_tool_agent(llm, mcp_prompt_string="TOOL LIST")

    spoken, statuses = await reply(agent)

    assert client.calls == [("weather", {})]
    assert statuses[-1]["status"] == "completed"
    assert "Sunny." in spoken
    assert "TOOL LIST" not in llm.requests[0].system
    assert "TOOL LIST" in llm.requests[1].system
    assert llm.requests[1].tools is None
    assistant, result = llm.requests[2].messages[-2:]
    assert assistant == {"role": "assistant", "content": "Looking. " + PROMPT_CALL}
    assert result == {"role": "user", "content": "sunny"}
    assert agent.prompt_mode_flag is True


async def test_ordinary_json_in_prompt_mode_is_just_text():
    """Only objects naming a tool are executed."""
    llm = OpenAIScript(['Here: {"a": 1} done.'])
    llm.support_tools = False
    agent, client = make_tool_agent(llm)

    spoken, _ = await reply(agent)

    assert spoken == 'Here: {"a": 1} done.'
    assert client.calls == []
    assert len(llm.requests) == 1


async def test_prompt_mode_without_executor():
    """A detected call without an executor is left as text."""
    llm = OpenAIScript([PROMPT_CALL])
    llm.support_tools = False
    manager, _, _ = tools()
    agent = make_agent(llm, use_mcpp=True, tool_manager=manager)

    spoken, _ = await reply(agent)

    assert "weather" in spoken


async def test_repeated_refusal_in_prompt_mode_ends_the_turn():
    """A second refusal must not loop."""
    llm = OpenAIScript([NO_TOOLS])
    agent, _ = make_tool_agent(llm)

    spoken, _ = await reply(agent)

    assert spoken == ""
    assert len(llm.requests) == 2


async def test_detector_state_does_not_leak_between_requests():
    """A half-finished object from one reply does not swallow the next."""
    llm = OpenAIScript(['{"mcp_server": "ser'], [PROMPT_CALL], ["Done."])
    llm.support_tools = False
    agent, client = make_tool_agent(llm)

    await reply(agent)
    await reply(agent, ask("again"))

    assert client.calls == [("weather", {})]
