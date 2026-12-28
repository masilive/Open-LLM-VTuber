"""Tool call parsing, execution results and JSON detection."""

import pytest

from src.open_llm_vtuber.mcpp.json_detector import StreamJSONDetector
from src.open_llm_vtuber.mcpp.tool_executor import (
    MAX_TOOL_RESULT_CHARS,
    ToolExecutor,
)
from src.open_llm_vtuber.mcpp.tool_manager import ToolManager
from src.open_llm_vtuber.mcpp.types import (
    FormattedTool,
    ToolCallFunctionObject,
    ToolCallObject,
)


class FakeServerCalls:
    """Stand in for the server process: return or raise what a test queued."""

    def __init__(self, response=None):
        """Initialize with the response to every call."""
        self.response = response
        self.calls = []

    async def call_tool(self, server_name, tool_name, tool_args):
        """Record the call and answer it."""
        self.calls.append((server_name, tool_name, tool_args))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def make_executor(response=None) -> tuple[ToolExecutor, FakeServerCalls]:
    """Build an executor over one known tool and one misconfigured tool."""
    client = FakeServerCalls(response)
    manager = ToolManager(
        initial_tools_dict={
            "search": FormattedTool({}, "web"),
            "orphan": FormattedTool({}, ""),
            "stagehand_navigate": FormattedTool({}, "browser"),
        }
    )
    return ToolExecutor(client, manager), client


def openai_call(arguments: str, name: str = "search", call_id: str = "c1"):
    """Build an OpenAI-style tool call."""
    return ToolCallObject(
        id=call_id, function=ToolCallFunctionObject(name=name, arguments=arguments)
    )


async def run(executor, calls, mode="OpenAI"):
    """Execute calls and return the status updates and the LLM results."""
    updates = [u async for u in executor.execute_tools(calls, mode)]
    return updates[:-1], updates[-1]["results"]


def test_tool_manager_lookups():
    """Formatted lists are returned per API, unknown tools are ``None``."""
    manager = ToolManager([{"o": 1}], [{"c": 1}], {"x": FormattedTool({}, "s")})

    assert manager.get_formatted_tools("OpenAI") == [{"o": 1}]
    assert manager.get_formatted_tools("Claude") == [{"c": 1}]
    assert manager.get_formatted_tools("Other") is None
    assert manager.get_tool("x").related_server == "s"
    assert manager.get_tool("y") is None
    assert ToolManager().get_formatted_tools("OpenAI") == []


def test_tool_call_round_trip():
    """A tool call survives serialization, including provider data."""
    call = ToolCallObject(
        id="i",
        index=2,
        function=ToolCallFunctionObject("f", "{}"),
        provider_data={"thought_signature": b"s"},
    )

    assert ToolCallObject.from_dict({**call.to_dict(), "index": 2}) == call
    assert "provider_data" not in ToolCallObject().to_dict()
    assert ToolCallObject.from_dict({}) == ToolCallObject()


@pytest.mark.parametrize("arguments", ["", "{}"])
async def test_call_without_arguments(arguments):
    """An empty argument string means no arguments, not a parse error."""
    executor, client = make_executor(
        {"content_items": [{"type": "text", "text": "done"}]}
    )

    updates, results = await run(executor, [openai_call(arguments)])

    assert client.calls == [("web", "search", {})]
    assert updates[-1]["status"] == "completed"
    assert results == [{"role": "tool", "tool_call_id": "c1", "content": "done"}]


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", "3"])
async def test_invalid_arguments_are_reported_to_the_model(arguments):
    """Unusable arguments produce an error result and no server call."""
    executor, client = make_executor()

    updates, results = await run(executor, [openai_call(arguments)])

    assert client.calls == []
    assert updates[0]["status"] == "error"
    assert "Invalid arguments" in results[0]["content"]


async def test_dict_calls_and_unsupported_calls():
    """Claude/prompt dictionaries are accepted; malformed calls are rejected."""
    executor, client = make_executor({"content_items": []})

    updates, results = await run(
        executor,
        [
            {"id": "a", "name": "search"},
            {"id": "b", "name": "search", "args": {"q": 1}},
            {"name": "search", "input": {}},
            "nonsense",
        ],
        "Claude",
    )

    assert [call[2] for call in client.calls] == [{}, {"q": 1}]
    assert [r["is_error"] for r in results] == [False, False, True, True]
    assert results[2]["tool_use_id"].startswith("parse_error_")
    assert updates[-1]["tool_name"] == "Unknown Tool"


async def test_parse_error_with_unknown_caller_mode_adds_no_result():
    """Result formatting returns nothing for a caller it does not know."""
    executor, _ = make_executor({"content_items": []})

    _, results = await run(executor, ["nonsense"], "Other")
    assert results == []
    _, results = await run(executor, [openai_call("{}")], "Other")
    assert results == []


@pytest.mark.parametrize(
    ("name", "message"),
    [("ghost", "is not available"), ("orphan", "Configuration error")],
)
async def test_unusable_tools(name, message):
    """Unknown or serverless tools yield an error result."""
    executor, client = make_executor()

    _, results = await run(executor, [openai_call("{}", name)])

    assert message in results[0]["content"]
    assert client.calls == []


async def test_server_error_result_is_marked():
    """An error reported by the server reaches the model as an error."""
    executor, _ = make_executor(
        {"content_items": [{"type": "error", "text": "bad query"}]}
    )

    updates, results = await run(executor, [openai_call("{}")], "Prompt")

    assert updates[-1]["status"] == "error"
    assert updates[-1]["content"] == "Error: bad query"
    assert results == [{"tool_id": "c1", "content": "bad query", "is_error": True}]


async def test_exception_details_are_not_exposed():
    """Exception text may hold secrets, so only the type is passed on."""
    executor, _ = make_executor(OSError("/home/user/.token is unreadable"))

    updates, results = await run(executor, [openai_call("{}")])

    assert "OSError" in results[0]["content"]
    assert ".token" not in results[0]["content"] + updates[-1]["content"]


async def test_all_text_blocks_are_joined_and_capped():
    """Every text block is kept, up to the size limit."""
    items = [
        {"type": "text", "text": "a" * MAX_TOOL_RESULT_CHARS},
        {"type": "text", "text": "tail"},
    ]
    executor, _ = make_executor({"content_items": items})

    _, results = await run(executor, [openai_call("{}")])

    content = results[0]["content"]
    assert content.startswith("a" * MAX_TOOL_RESULT_CHARS)
    assert content.endswith("[truncated 5 characters]")


async def test_short_text_blocks_are_joined():
    """Small results are passed through unchanged."""
    items = [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    executor, _ = make_executor({"content_items": items})

    _, results = await run(executor, [openai_call("{}")])

    assert results[0]["content"] == "one\ntwo"


@pytest.mark.parametrize("mode", ["Claude", "OpenAI", "Prompt", "Other"])
async def test_image_results(mode):
    """Claude receives image blocks; text-only APIs get a note."""
    items = [
        {"type": "text", "text": "see"},
        {"type": "image", "data": "QQ==", "mimeType": "image/png"},
        {"type": "image"},
    ]
    executor, _ = make_executor({"content_items": items, "metadata": {}})

    updates, results = await run(executor, [openai_call("{}")], mode)

    assert "[Tool returned 2 image(s)]" in updates[-1]["content"]
    if mode == "Claude":
        assert [block["type"] for block in results[0]["content"]] == ["text", "image"]
        assert results[0]["content"][1]["source"]["media_type"] == "image/png"
    elif mode != "Other":
        assert "[Tool returned 2 image(s)]" in results[0]["content"]
    else:
        assert results == []


async def test_claude_image_without_usable_data():
    """An unusable image with no text leaves the result content empty."""
    executor, _ = make_executor({"content_items": [{"type": "image"}]})

    _, results = await run(executor, [openai_call("{}")], "Claude")

    assert results[0]["content"] == ""


async def test_live_view_data_is_forwarded():
    """Browser tools can attach a live view link to their status."""
    response = {
        "metadata": {"liveViewData": {"url": "http://view"}},
        "content_items": [{"type": "text", "text": "x" * 200, "data": "d"}],
    }
    executor, _ = make_executor(response)

    updates, _ = await run(executor, [openai_call("{}", "stagehand_navigate")])
    assert updates[-1]["browser_view"] == {"url": "http://view"}

    response["metadata"] = {}
    updates, _ = await run(executor, [openai_call("{}", "stagehand_navigate")])
    assert "browser_view" not in updates[-1]


async def test_run_single_tool_accepts_missing_input():
    """``None`` input is sent to the server as an empty object."""
    executor, client = make_executor({"content_items": []})

    is_error, text, _, _ = await executor.run_single_tool("search", "1", None)

    assert (is_error, text) == (False, "")
    assert client.calls == [("web", "search", {})]


def test_claude_result_fallbacks():
    """Empty content is replaced by a message only for errors."""
    executor, _ = make_executor()

    assert (
        executor.format_tool_result("Claude", "i", "", True)["content"]
        == "Error occurred during tool execution."
    )
    assert executor.format_tool_result("Claude", "i", "", False)["content"] == ""
    blocks = [{"type": "text", "text": "a"}]
    assert (
        executor.format_tool_result("Claude", "i", blocks, False)["content"] is blocks
    )


def test_prompt_json_tool_parsing():
    """Arguments may be an object, a JSON string or absent."""
    executor, _ = make_executor()
    call = {"mcp_server": "web", "tool": "search"}

    parsed = executor.process_tool_from_prompt_json(
        [
            {**call, "arguments": {"q": 1}},
            {**call, "arguments": '{"q": 2}'},
            {**call, "arguments": ""},
            {**call},
            {**call, "arguments": "[1]"},
            {**call, "arguments": "{oops"},
            {**call, "arguments": 5},
            {"tool": "search"},
            {"mcp_server": "web"},
            {"weather": "sunny"},
        ]
    )

    assert [p["args"] for p in parsed] == [{"q": 1}, {"q": 2}, {}, {}]
    assert [p["id"] for p in parsed] == [f"prompt_tool_{i}" for i in range(4)]


def detect(*chunks: str) -> list:
    """Feed chunks to a new detector and collect the objects found."""
    detector = StreamJSONDetector()
    return [obj for chunk in chunks for obj in detector.process_chunk(chunk)]


@pytest.mark.parametrize(
    "text",
    [
        'Sad :{ now {"tool": "x"}',
        'set {a, b} then {"tool": "x"}',
        '{{"tool": "x"}',
        'f(x) { return {"tool": "x"}',
    ],
)
def test_stray_braces_do_not_hide_a_later_object(text):
    """A brace that cannot start an object is dropped at once."""
    assert detect(*text) == [{"tool": "x"}]


def test_empty_and_spaced_objects_are_found():
    """Whitespace after the brace is valid JSON."""
    assert detect("{ }", '{\n  "a": {"b": "}\\"{"}}') == [{}, {"a": {"b": '}"{'}}]


def test_incomplete_object_is_buffered_and_reset():
    """The partial object is visible until it completes or is reset."""
    detector = StreamJSONDetector()

    assert detector.process_chunk('text {"a": ') == []
    assert detector.buffer == '{"a": '
    detector.reset()
    assert detector.buffer == ""
    assert detector.process_chunk("1}") == []


def test_invalid_and_non_object_candidates():
    """Balanced but invalid text is ignored."""
    detector = StreamJSONDetector()

    assert detector.process_chunk('{"a" 1}') == []
    assert detector.process_chunk('{"a": 1}') == [{"a": 1}]
    assert detector.get_all_jsons() == [{"a": 1}]


def test_non_object_json_is_rejected(monkeypatch):
    """Only objects are returned, whatever the parser produces."""
    monkeypatch.setattr(
        "src.open_llm_vtuber.mcpp.json_detector.json.loads", lambda text: [1]
    )

    assert detect('{"a": 1}') == []
