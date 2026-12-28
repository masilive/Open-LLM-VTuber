"""MCP client, registry and adapter tests against a real stdio MCP server."""

import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from src.open_llm_vtuber.mcpp import mcp_client as mcp_client_module
from src.open_llm_vtuber.mcpp.mcp_client import MCPClient
from src.open_llm_vtuber.mcpp.server_registry import ServerRegistry
from src.open_llm_vtuber.mcpp.tool_adapter import ToolAdapter
from src.open_llm_vtuber.mcpp.tool_executor import ToolExecutor
from src.open_llm_vtuber.mcpp.tool_manager import ToolManager
from src.open_llm_vtuber.mcpp.types import FormattedTool
from src.open_llm_vtuber.mcpp.utils.path import validate_file

SERVER_SOURCE = '''
import asyncio
import os
import time

from mcp.server.fastmcp import FastMCP, Image

server = FastMCP("fixture")


@server.tool()
def echo(text: str) -> str:
    """Echo the text."""
    return text


@server.tool()
def pid() -> str:
    """Return the server process id."""
    with open(os.environ["STARTS_LOG"], "r", encoding="utf-8") as log:
        log.read()
    return str(os.getpid())


@server.tool()
def fail() -> str:
    """Always fails."""
    raise ValueError("it broke")


@server.tool()
def crash() -> str:
    """Kill the server."""
    os._exit(1)


@server.tool()
def picture() -> Image:
    """Return an image."""
    return Image(data=b"png-bytes", format="png")


@server.tool()
def nothing() -> list:
    """Return no content."""
    return []


@server.tool()
async def slow() -> str:
    """Sleep without blocking the server."""
    await asyncio.sleep(30)
    return "late"


@server.tool()
def freeze() -> str:
    """Block the whole server."""
    time.sleep(30)
    return "late"


with open(os.environ["STARTS_LOG"], "a", encoding="utf-8") as log:
    log.write("start\\n")
server.run()
'''


@pytest.fixture
def server_config(tmp_path) -> Path:
    """Write a fixture MCP server and a registry config that launches it."""
    script = tmp_path / "fixture_server.py"
    script.write_text(SERVER_SOURCE, encoding="utf-8")
    env = {"STARTS_LOG": str(tmp_path / "starts.log")}
    fixture = {"command": sys.executable, "args": [str(script)], "env": env}
    config = tmp_path / "mcp_servers.json"
    config.write_text(
        json.dumps(
            {
                "mcp_servers": {
                    "fixture": fixture,
                    # Long enough for a slow machine to start the server.
                    "impatient": {**fixture, "timeout": 5},
                    "exits": {
                        "command": sys.executable,
                        "args": ["-c", "raise SystemExit(3)"],
                    },
                    "missing": {"command": str(tmp_path / "no-such-bin"), "args": []},
                    "hangs": {
                        "command": sys.executable,
                        "args": ["-c", "import sys; sys.stdin.read()"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return config


def starts(config: Path) -> int:
    """Count how many times the fixture server process was started."""
    log = config.parent / "starts.log"
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


@pytest.fixture
async def client(server_config):
    """Provide a client that is closed after the test."""
    client = MCPClient(ServerRegistry(server_config))
    yield client
    await client.aclose()


async def test_concurrent_callers_share_one_server_process(client, server_config):
    """Calls racing to start a server must not start it twice."""
    results = await asyncio.gather(
        client.call_tool("fixture", "pid", {}),
        client.call_tool("fixture", "pid", {}),
        client.call_tool("fixture", "echo", {"text": "hi"}),
    )

    assert results[0]["content_items"] == results[1]["content_items"]
    assert results[2]["content_items"] == [{"type": "text", "text": "hi"}]
    assert starts(server_config) == 1
    assert list(client.active_sessions) == ["fixture"]


async def test_close_from_another_task_releases_the_server(server_config):
    """A connection opened in one task can be closed by any other task."""
    client = MCPClient(ServerRegistry(server_config))
    await asyncio.create_task(client.call_tool("fixture", "echo", {"text": "a"}))

    await asyncio.create_task(client.aclose())

    assert client.active_sessions == {}
    again = await client.call_tool("fixture", "echo", {"text": "b"})
    assert again["content_items"][0]["text"] == "b"
    assert starts(server_config) == 2
    await client.aclose()


async def test_list_tools_is_cached(client):
    """The tool list is fetched once per client."""
    first = await client.list_tools("fixture")
    second = await client.list_tools("fixture")

    assert first is second
    assert {"echo", "fail", "picture"} <= {tool.name for tool in first}


async def test_tool_errors_images_and_empty_results(client):
    """Each kind of tool response is converted to content items."""
    failed = await client.call_tool("fixture", "fail", {})
    image = await client.call_tool("fixture", "picture", {})
    empty = await client.call_tool("fixture", "nothing", {})

    assert failed["content_items"][0]["type"] == "error"
    assert "it broke" in failed["content_items"][0]["text"]
    assert image["content_items"][0]["type"] == "image"
    assert image["content_items"][0]["mimeType"] == "image/png"
    assert empty["content_items"] == [{"type": "text", "text": ""}]


async def test_crashed_server_is_restarted_on_the_next_call(client, server_config):
    """A dead server is evicted, and the call that killed it is not repeated."""
    before = await client.call_tool("fixture", "pid", {})

    with pytest.raises(Exception, match="Connection closed"):
        await client.call_tool("fixture", "crash", {})

    assert client.active_sessions == {}
    after = await client.call_tool("fixture", "pid", {})
    assert after["content_items"] != before["content_items"]
    assert starts(server_config) == 2


async def test_slow_tool_times_out_but_keeps_a_responsive_server(client, server_config):
    """A request timeout alone does not restart a server that still answers."""
    with pytest.raises(Exception, match="Timed out"):
        await client.call_tool("impatient", "slow", {})

    assert "impatient" in client.active_sessions
    await client.call_tool("impatient", "echo", {"text": "still here"})
    assert starts(server_config) == 1


async def test_frozen_server_is_discarded(client, monkeypatch):
    """A server that stops answering pings is dropped."""
    monkeypatch.setattr(mcp_client_module, "PING_TIMEOUT_SECONDS", 0.2)

    with pytest.raises(Exception, match="Timed out"):
        await client.call_tool("impatient", "freeze", {})

    assert "impatient" not in client.active_sessions


async def test_failed_tool_listing_discards_a_dead_server(client, monkeypatch):
    """``list_tools`` on a server that died evicts it."""
    await client.call_tool("fixture", "echo", {"text": "x"})
    with pytest.raises(Exception):
        await client.call_tool("fixture", "crash", {})
    await client.call_tool("fixture", "echo", {"text": "x"})

    session = client.active_sessions["fixture"]

    async def broken(*args, **kwargs):
        raise OSError("pipe")

    monkeypatch.setattr(session, "list_tools", broken)
    monkeypatch.setattr(session, "send_ping", broken)

    with pytest.raises(OSError):
        await client.list_tools("fixture")
    assert client.active_sessions == {}


@pytest.mark.parametrize("server", ["exits", "missing"])
async def test_server_that_cannot_start_raises_and_can_be_retried(client, server):
    """Start failures surface as ``RuntimeError`` and leave nothing behind."""
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Failed to connect"):
            await client.call_tool(server, "echo", {})
    assert client.active_sessions == {}


@pytest.mark.parametrize("delay", [0, 0.3])
async def test_close_while_a_server_is_starting(server_config, delay):
    """Closing during initialization releases the caller that is waiting."""
    client = MCPClient(ServerRegistry(server_config))
    call = asyncio.create_task(client.call_tool("hangs", "echo", {}))
    await asyncio.sleep(delay)

    await asyncio.wait_for(client.aclose(), 10)

    with pytest.raises(RuntimeError, match="Failed to connect"):
        await asyncio.wait_for(call, 10)


async def test_unknown_server_and_bad_registry(client):
    """Unknown names and wrong registry objects are rejected."""
    with pytest.raises(ValueError, match="not found"):
        await client.call_tool("nope", "echo", {})
    with pytest.raises(TypeError):
        MCPClient(object())


async def test_context_manager_closes_and_lets_errors_through(server_config):
    """Leaving the context closes connections even after an error."""
    with pytest.raises(KeyError):
        async with MCPClient(ServerRegistry(server_config)) as client:
            await client.call_tool("fixture", "echo", {"text": "x"})
            raise KeyError("boom")

    assert client.active_sessions == {}


async def test_tool_bundle_starts_each_server_once(server_config):
    """Prompt, API schemas and raw tools come from a single discovery."""
    adapter = ToolAdapter(ServerRegistry(server_config))

    prompt, openai_tools, claude_tools, raw = await adapter.get_tool_bundle(
        ["fixture", "unknown", "exits"]
    )

    assert starts(server_config) == 1
    assert "Server: fixture" in prompt and "echo" in prompt
    assert "Server: exits" not in prompt
    assert {tool["function"]["name"] for tool in openai_tools} == set(raw)
    assert {tool["name"] for tool in claude_tools} == set(raw)
    assert raw["echo"].related_server == "fixture"
    assert (await adapter.get_tools(["fixture"]))[0] == prompt


async def test_tool_executor_runs_a_real_tool(server_config):
    """The executor turns a real server response into an LLM tool result."""
    adapter = ToolAdapter(ServerRegistry(server_config))
    _, openai_tools, claude_tools, raw = await adapter.get_tool_bundle(["fixture"])
    manager = ToolManager(openai_tools, claude_tools, raw)
    async with MCPClient(adapter.server_registery) as client:
        executor = ToolExecutor(client, manager)
        updates = [
            update
            async for update in executor.execute_tools(
                [{"id": "1", "name": "echo", "input": {"text": "pong"}}], "Claude"
            )
        ]

    assert [u.get("status") for u in updates[:-1]] == ["running", "completed"]
    assert updates[-1]["results"][0]["content"] == "pong"


async def test_adapter_records_unexpected_server_errors(monkeypatch, server_config):
    """An unexpected discovery error skips that server only."""
    adapter = ToolAdapter(ServerRegistry(server_config))

    async def explode(self, server_name):
        raise KeyError(server_name)

    monkeypatch.setattr(MCPClient, "list_tools", explode)

    servers_info, tools = await adapter.get_server_and_tool_info(["fixture"])

    assert servers_info == {"fixture": {}}
    assert tools == {}
    assert adapter.construct_mcp_prompt_string(servers_info) == ""


async def test_adapter_without_servers(server_config, tmp_path, monkeypatch):
    """No enabled server means no tools and an empty prompt."""
    monkeypatch.chdir(tmp_path)
    adapter = ToolAdapter()

    assert await adapter.get_tool_bundle([]) == ("", [], [], {})
    assert adapter.format_tools_for_api({}) == ([], [])


def test_schema_formatting_keeps_structure_and_fills_gaps(server_config):
    """Nested schemas survive; only what the APIs require is added."""
    schema = {
        "type": "object",
        "$defs": {"Item": {"type": "object"}},
        "properties": {
            "items": {"type": "array"},
            "choice": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "ref": {"$ref": "#/$defs/Item", "description": "An item"},
            "bare": {"title": "Bare value"},
            "tags": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["items"],
    }
    adapter = ToolAdapter(ServerRegistry(server_config))

    openai_tools, claude_tools = adapter.format_tools_for_api(
        {
            "t": FormattedTool(schema, "s", description=None),
            "empty": FormattedTool({}, "s", description="d"),
            "bad": "not a tool",
        }
    )

    params = openai_tools[0]["function"]["parameters"]
    assert openai_tools[0]["function"]["description"] == "No description provided."
    assert params["additionalProperties"] is False
    assert params["$defs"] == schema["$defs"]
    assert params["properties"]["items"]["items"] == {"type": "string"}
    assert "type" not in params["properties"]["choice"]
    assert "type" not in params["properties"]["ref"]
    assert params["properties"]["ref"]["description"] == "An item"
    assert params["properties"]["bare"] == {
        "title": "Bare value",
        "type": "string",
        "description": "Bare value",
    }
    assert params["properties"]["tags"]["items"] == {"type": "integer"}
    assert claude_tools[0]["input_schema"]["required"] == ["items"]
    assert "items" not in claude_tools[0]["input_schema"]["properties"]["items"]
    assert claude_tools[1]["input_schema"] == {
        "type": "object",
        "properties": {},
        "required": [],
    }
    assert "items" not in schema["properties"]["items"], "input must not change"


def test_prompt_string_handles_missing_descriptions(server_config):
    """Tools without a description or parameters are still listed."""
    adapter = ToolAdapter(ServerRegistry(server_config))

    prompt = adapter.construct_mcp_prompt_string(
        {"s": {"a": {"description": None, "parameters": {"p": {}}, "required": []}}}
    )

    assert "Description: No description available." in prompt
    assert "Type: string" in prompt
    assert "Required" not in prompt
    bare = adapter.construct_mcp_prompt_string({"s": {"b": {"description": "B"}}})
    assert "Parameters" not in bare


def test_registry_loading_rules(tmp_path, monkeypatch):
    """Invalid entries and unavailable runtimes are skipped, timeouts parsed."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    config = tmp_path / "servers.json"
    config.write_text(
        json.dumps(
            {
                "mcp_servers": {
                    "no-args": {"command": "python"},
                    "n": {"command": "npx", "args": []},
                    "u": {"command": "uvx", "args": []},
                    "j": {"command": "node", "args": []},
                    "ok": {"command": "python", "args": [], "timeout": 2.5},
                    "bad": {"command": "python", "args": [], "timeout": "10"},
                    "negative": {"command": "python", "args": [], "timeout": -1},
                }
            }
        ),
        encoding="utf-8",
    )

    registry = ServerRegistry(config)

    assert set(registry.servers) == {"ok", "bad", "negative"}
    assert registry.get_server("ok").timeout == timedelta(seconds=2.5)
    assert registry.get_server("bad").timeout is None
    assert registry.get_server("negative").timeout is None
    registry.remove_server("ok")
    registry.remove_server("ok")
    assert registry.get_server("ok") is None


def test_registry_with_available_runtimes(tmp_path, monkeypatch):
    """Runtime-specific servers load when the runtime is on the path."""
    monkeypatch.setattr("shutil.which", lambda name: name)
    config = tmp_path / "servers.json"
    servers = {name: {"command": name, "args": []} for name in ("npx", "uvx", "node")}
    config.write_text(json.dumps({"mcp_servers": servers}), encoding="utf-8")

    assert set(ServerRegistry(config).servers) == {"npx", "uvx", "node"}


def test_registry_rejects_missing_files_and_accepts_empty_config(tmp_path):
    """A missing config is an error; an empty one yields no servers."""
    with pytest.raises(ValueError):
        ServerRegistry(tmp_path / "absent.json")
    with pytest.raises(ValueError):
        validate_file(tmp_path)
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")

    assert ServerRegistry(empty).servers == {}
    assert validate_file(empty) == empty.absolute()


async def test_stopped_connection_reports_itself_dead(client):
    """A connection that has shut down is not treated as alive."""
    await client.call_tool("fixture", "echo", {"text": "x"})
    connection = client._connections["fixture"]

    await connection.close()

    assert await connection.is_alive() is False
