"""The MCP tool policy: blocked tools, and calls the user approves by replying."""

import pytest
from loguru import logger
from mcp.types import Tool
from pydantic import ValidationError

from src.open_llm_vtuber.config_manager.agent import (
    BasicMemoryAgentConfig,
    MCPToolPolicy,
)
from src.open_llm_vtuber.mcpp import tool_adapter as adapter_module
from src.open_llm_vtuber.mcpp.tool_adapter import ToolAdapter
from src.open_llm_vtuber.mcpp.tool_approval import ToolApprovals, is_approval
from src.open_llm_vtuber.mcpp.tool_executor import ToolExecutor

from tests.test_agent_basic_memory import (
    FakeMCP,
    OpenAIScript,
    ask,
    call,
    make_agent,
    memory,
    reply,
    tools,
)

OSLO = {"city": "Oslo"}


def make_executor(**policy) -> tuple[ToolExecutor, FakeMCP]:
    """Build an executor for the weather tool under a policy."""
    manager, _, client = tools()
    return ToolExecutor(client, manager, MCPToolPolicy(**policy)), client


async def run(executor, mode="OpenAI", name="weather", args=OSLO):
    """Execute one call and return its statuses and the results for the model."""
    updates = [
        update
        async for update in executor.execute_tools(
            [{"id": "c1", "name": name, "input": args}], mode
        )
    ]
    return updates[:-1], updates[-1]["results"]


# Approval words


@pytest.mark.parametrize(
    "text", ["yes", "Yes.", "  YES,  please! ", "Yes, go ahead.", "是的。", "はい"]
)
def test_approval_words(text):
    assert is_approval(text)


@pytest.mark.parametrize(
    "text", ["", None, "no", "yesterday", "yes but not yet", "I said yes", "ok"]
)
def test_anything_else_is_not_approval(text):
    assert not is_approval(text)


def test_an_approval_covers_one_exact_call_once():
    approvals = ToolApprovals()
    approvals.hold("weather", OSLO)
    assert approvals.note() == ""
    assert not approvals.take("weather", OSLO)

    approvals.answer("yes")

    assert 'weather {"city": "Oslo"}' in approvals.note()
    assert not approvals.take("weather", {"city": "Rome"})
    assert not approvals.take("news", OSLO)
    assert approvals.take("weather", OSLO)
    assert not approvals.take("weather", OSLO)


@pytest.mark.parametrize("forget", ["start_turn", "clear"])
def test_held_calls_are_forgotten(forget):
    approvals = ToolApprovals()
    approvals.hold("weather", OSLO)
    getattr(approvals, forget)()
    approvals.answer("yes")
    assert not approvals.take("weather", OSLO)


@pytest.mark.parametrize("forget", ["end_turn", "clear"])
def test_unused_approvals_expire(forget):
    approvals = ToolApprovals()
    approvals.hold("weather", OSLO)
    approvals.answer("yes")
    getattr(approvals, forget)()
    assert not approvals.take("weather", OSLO)


def test_another_answer_drops_the_held_call():
    approvals = ToolApprovals()
    approvals.hold("weather", OSLO)
    approvals.answer("tell me a joke")
    approvals.answer("yes")
    assert not approvals.take("weather", OSLO)


# Configuration


def test_policy_actions():
    policy = MCPToolPolicy(default="confirm", tools={"search": "allow"})
    assert policy.action_for("search") == "allow"
    assert policy.action_for("fetch_content") == "confirm"
    assert MCPToolPolicy().action_for("anything") == "allow"
    assert MCPToolPolicy(tools=None).tools == {}
    with pytest.raises(ValidationError):
        MCPToolPolicy(tools={"search": "ask"})
    with pytest.raises(ValidationError):
        MCPToolPolicy(defualt="deny")


def test_policy_is_optional_in_the_agent_config():
    assert BasicMemoryAgentConfig(llm_provider="ollama_llm").mcp_tool_policy is None
    config = BasicMemoryAgentConfig(
        llm_provider="ollama_llm", mcp_tool_policy={"default": "deny"}
    )
    assert config.mcp_tool_policy.action_for("search") == "deny"


# Tool discovery


class Listing:
    """An MCP client that reports the tools of two servers."""

    servers = {"web": ["search", "fetch"], "clock": ["now"]}

    def __init__(self, registry):
        """Ignore the registry."""

    async def __aenter__(self):
        """Enter the client context."""
        return self

    async def __aexit__(self, *exc):
        """Leave the client context."""

    async def list_tools(self, server_name):
        """List the tools of one server."""
        return [
            Tool(name=name, description=name, inputSchema={"type": "object"})
            for name in self.servers[server_name]
        ]


@pytest.fixture
def warnings():
    """Collect warning messages."""
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(sink)


@pytest.fixture
def adapter(monkeypatch):
    """A tool adapter over the two listed servers."""
    monkeypatch.setattr(adapter_module, "MCPClient", Listing)
    registry = type("Registry", (), {"servers": Listing.servers})()
    return ToolAdapter(registry)


async def test_denied_tools_are_never_offered_to_the_model(adapter, warnings):
    policy = MCPToolPolicy(tools={"fetch": "deny", "now": "deny", "serch": "deny"})

    prompt, openai_tools, claude_tools, raw = await adapter.get_tool_bundle(
        ["web", "clock"], policy
    )

    assert list(raw) == ["search"]
    assert [tool["function"]["name"] for tool in openai_tools] == ["search"]
    assert [tool["name"] for tool in claude_tools] == ["search"]
    assert "search" in prompt
    assert "fetch" not in prompt and "clock" not in prompt
    assert any("serch" in message for message in warnings)


async def test_without_denials_every_tool_is_offered(adapter, warnings):
    _, _, _, raw = await adapter.get_tool_bundle(["web", "clock"], MCPToolPolicy())
    assert sorted(raw) == ["fetch", "now", "search"]
    assert warnings == []


# Execution


@pytest.mark.parametrize("mode", ["OpenAI", "Claude", "Prompt"])
async def test_denied_call_never_reaches_the_server(mode):
    executor, client = make_executor(default="deny")

    statuses, results = await run(executor, mode)

    assert client.calls == []
    assert [status["status"] for status in statuses] == ["error"]
    assert "Blocked" in statuses[0]["content"]
    assert "blocked" in results[0]["content"]


async def test_held_call_runs_only_after_the_user_says_yes():
    executor, client = make_executor(tools={"weather": "confirm"})

    statuses, results = await run(executor)

    assert client.calls == []
    assert 'Reply "yes" to run: weather {"city": "Oslo"}' in statuses[0]["content"]
    assert statuses[0]["approval_request"] == 'weather {"city": "Oslo"}'
    assert "was not run" in results[0]["content"]

    executor.approvals.answer("Yes.")
    statuses, results = await run(executor)

    assert client.calls == [("weather", OSLO)]
    assert [status["status"] for status in statuses] == ["running", "completed"]
    assert results[0]["content"] == "sunny"


async def test_changed_arguments_need_a_new_approval():
    executor, client = make_executor(default="confirm")
    await run(executor)
    executor.approvals.answer("yes")

    await run(executor, args={"city": "Rome"})

    assert client.calls == []


async def test_unknown_tool_is_reported_instead_of_held():
    executor, client = make_executor(default="confirm")

    statuses, _ = await run(executor, name="missing")

    assert "not available" in statuses[-1]["content"]
    assert executor.approvals.note() == ""


async def test_refusal_without_a_result_format():
    executor, _ = make_executor(default="deny")
    _, results = await run(executor, mode="Other")
    assert results == []


# Agent turns


def confirming_agent(*replies):
    """Build an agent whose weather tool needs approval."""
    manager, _, client = tools()
    executor = ToolExecutor(client, manager, MCPToolPolicy(default="confirm"))
    llm = OpenAIScript(*replies)
    agent = make_agent(llm, use_mcpp=True, tool_manager=manager, tool_executor=executor)
    return agent, llm, client


def sent_text(request) -> str:
    """Return the text of the last user message of a request."""
    for message in reversed(request.messages):
        if message["role"] == "user":
            return " ".join(part.get("text", "") for part in message["content"])


async def test_user_approves_a_tool_by_replying():
    agent, llm, client = confirming_agent(
        [[call()]], ["May I check?"], [[call()]], ["Sunny."], ["Done."]
    )

    agent.observe_user_message("weather?")
    text, statuses = await reply(agent, ask("weather?"))
    assert client.calls == []
    assert "May I check?" in text
    assert statuses[0]["status"] == "error"

    agent.observe_user_message("yes")
    text, _ = await reply(agent, ask("yes"))
    assert client.calls == [("weather", OSLO)]
    assert "approved these tool calls" in sent_text(llm.requests[2])
    assert all("approved" not in content for _, content in memory(agent))

    agent.observe_user_message("thanks")
    await reply(agent, ask("thanks"))
    assert "approved" not in sent_text(llm.requests[-1])


async def test_a_turn_the_user_did_not_start_drops_the_held_call():
    agent, _, client = confirming_agent(
        [[call()]], ["May I check?"], ["Nice day."], [[call()]], ["May I?"]
    )
    await reply(agent)

    await reply(agent, ask("say something", metadata={"skip_memory": True}))
    agent.observe_user_message("yes")
    await reply(agent, ask("yes"))

    assert client.calls == []


async def test_loading_a_history_drops_the_held_call(monkeypatch):
    agent, _, client = confirming_agent([[call()]], ["May I check?"])
    await reply(agent)
    monkeypatch.setattr(
        "src.open_llm_vtuber.agent.agents.basic_memory_agent.get_history",
        lambda conf_uid, history_uid: [],
    )

    agent.set_memory_from_history("conf", "history")
    agent.observe_user_message("yes")

    assert not agent._tool_executor.approvals.take("weather", OSLO)


async def test_an_agent_without_tools_ignores_approvals():
    agent = make_agent(OpenAIScript(["Hi."]))
    agent.observe_user_message("yes")
    text, _ = await reply(agent)
    assert text == "Hi."
