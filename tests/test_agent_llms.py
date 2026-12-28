"""Stateless LLM clients, tested with the vendor SDK or network replaced."""

import asyncio
import importlib
import json
import sys
import threading
import time
import types as python_types
from types import SimpleNamespace

import httpx
import pytest
import requests
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from openai import APIConnectionError, APIError, NOT_GIVEN, RateLimitError
from openai.types.chat import ChatCompletionChunk

from src.open_llm_vtuber.agent import stateless_llm_factory
from src.open_llm_vtuber.agent.api_key_resolver import resolve_api_key
from src.open_llm_vtuber.agent.stateless_llm import ollama_llm
from src.open_llm_vtuber.agent.stateless_llm import stateless_llm_with_template
from src.open_llm_vtuber.agent.stateless_llm.claude_llm import AsyncLLM as ClaudeLLM
from src.open_llm_vtuber.agent.stateless_llm.gemini_llm import AsyncLLM as GeminiLLM
from src.open_llm_vtuber.agent.stateless_llm.openai_compatible_llm import (
    AsyncLLM as OpenAILLM,
)
from src.open_llm_vtuber.agent.stateless_llm.stateless_llm_interface import (
    LLMErrorMessage,
    StatelessLLMInterface,
)

USER = [{"role": "user", "content": "hi"}]


async def collect(stream) -> list:
    """Drain an async iterator."""
    return [item async for item in stream]


# OpenAI compatible


class FakeOpenAIStream:
    """The part of ``openai.AsyncStream`` the client uses."""

    def __init__(self, chunks):
        """Initialize with the chunks to stream."""
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        """Yield the chunks."""
        for chunk in self.chunks:
            yield chunk

    async def close(self):
        """Record that the response was closed."""
        self.closed = True


def openai_llm(*responses) -> tuple[OpenAILLM, list]:
    """Build a real client whose HTTP layer returns the queued responses."""
    llm = OpenAILLM(model="m", base_url="http://llm.invalid/v1")
    requests_made = []
    queue = list(responses)

    async def create(**kwargs):
        requests_made.append(kwargs)
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    llm.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return llm, requests_made


def chunk(content=None, tool_calls=None, choices=True) -> ChatCompletionChunk:
    """Build a real SDK chunk."""
    delta = {"content": content, "tool_calls": tool_calls}
    return ChatCompletionChunk.model_validate(
        {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": delta}] if choices else [],
        }
    )


def fragment(index=0, call_id=None, name=None, arguments=None, function=True):
    """Build one streamed tool-call fragment."""
    data = {"index": index, "id": call_id, "type": "function" if call_id else None}
    if function:
        data["function"] = {"name": name, "arguments": arguments}
    return data


async def test_openai_streams_text_and_sends_system_prompt():
    """Text deltas pass through and the response is closed."""
    stream = FakeOpenAIStream(
        [chunk(choices=False), chunk("Hel"), chunk(), chunk("lo")]
    )
    llm, sent = openai_llm(stream)

    events = await collect(llm.chat_completion(USER, system="sys"))

    assert events == ["Hel", "", "lo"]
    assert stream.closed
    assert sent[0]["messages"][0] == {"role": "system", "content": "sys"}


@pytest.mark.parametrize("tools", [[], None, NOT_GIVEN])
async def test_openai_never_sends_an_empty_tool_list(tools):
    """The API rejects ``tools=[]``."""
    llm, sent = openai_llm(FakeOpenAIStream([chunk("a")]))

    await collect(llm.chat_completion(USER, tools=tools))

    assert sent[0]["tools"] is NOT_GIVEN
    assert sent[0]["messages"] == USER


async def test_openai_assembles_fragmented_tool_calls():
    """Fragments are merged by index; a missing ID is generated."""
    llm, sent = openai_llm(
        FakeOpenAIStream(
            [
                chunk(tool_calls=[fragment(0, "a", "search", '{"q":')]),
                chunk(tool_calls=[fragment(0, arguments=" 1}")]),
                chunk(tool_calls=[fragment(1, None, "noid", None)]),
                chunk(tool_calls=[fragment(1, function=False)]),
                chunk("after"),
                chunk(tool_calls=[fragment(0, "b", "again", "{}")]),
            ]
        )
    )

    events = await collect(llm.chat_completion(USER, tools=[{"type": "function"}]))

    first, text, second = events
    assert [c.function.name for c in first] == ["search", "noid"]
    assert first[0].function.arguments == '{"q": 1}'
    assert first[0].id == "a"
    assert first[1].id.startswith("call_")
    assert text == "after"
    assert second[0].id == "b"
    assert sent[0]["tools"] == [{"type": "function"}]


async def test_openai_without_tool_support_ignores_tools():
    """Once tools are refused, later requests do not send them."""
    request = httpx.Request("POST", "http://llm.invalid")
    error = APIError("model does not support tools", request, body=None)
    llm, sent = openai_llm(error, FakeOpenAIStream([chunk("plain")]))

    first = await collect(llm.chat_completion(USER, tools=[{"type": "function"}]))
    second = await collect(llm.chat_completion(USER, tools=[{"type": "function"}]))

    assert first == ["__API_NOT_SUPPORT_TOOLS__"]
    assert second == ["plain"]
    assert llm.support_tools is False
    assert sent[1]["tools"] is NOT_GIVEN


@pytest.mark.parametrize(
    "error",
    [
        APIConnectionError(request=httpx.Request("POST", "http://llm.invalid")),
        RateLimitError(
            "slow down",
            response=httpx.Response(
                429, request=httpx.Request("POST", "http://llm.invalid")
            ),
            body=None,
        ),
        APIError("broken", httpx.Request("POST", "http://llm.invalid"), body=None),
    ],
)
async def test_openai_failures_are_marked_as_errors(error):
    """Failure text is distinguishable from a model reply."""
    llm, _ = openai_llm(error)

    events = await collect(llm.chat_completion(USER))

    assert len(events) == 1
    assert isinstance(events[0], LLMErrorMessage)
    assert events[0].startswith("Error calling the chat endpoint")


# Claude


class Dump(SimpleNamespace):
    """Stand in for an SDK model with ``model_dump``."""

    def model_dump(self, **kwargs):
        """Return the attributes."""
        return dict(vars(self))


def event(kind, **fields):
    """Build a Claude stream event."""
    return SimpleNamespace(type=kind, **fields)


def claude_llm(events=(), error=None, **kwargs) -> tuple[ClaudeLLM, list]:
    """Build a real Claude client with a scripted message stream."""
    llm = ClaudeLLM(model="claude-test", llm_api_key="test-key", **kwargs)
    sent = []

    class Stream:
        async def __aenter__(self):
            if error:
                raise error
            return self

        async def __aexit__(self, *exc_info):
            return False

        async def __aiter__(self):
            for item in events:
                yield item

    def stream(**request):
        sent.append(request)
        return Stream()

    llm.client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
    return llm, sent


async def test_claude_translates_stream_events():
    """Text, tool use and message events are converted."""
    tool = event("tool_use", id="t1", name="search")
    llm, sent = claude_llm(
        [
            event("message_start", message=Dump(id="m")),
            event("content_block_start", index=0, content_block=event("text")),
            event("content_block_delta", index=0, delta=event("text_delta", text="hi")),
            event("content_block_stop", index=0),
            event("content_block_start", index=1, content_block=tool),
            event(
                "content_block_delta",
                index=1,
                delta=event("input_json_delta", partial_json='{"q": 1}'),
            ),
            event(
                "content_block_delta",
                index=7,
                delta=event("input_json_delta", partial_json="x"),
            ),
            event("content_block_delta", index=1, delta=event("other_delta")),
            event("content_block_stop", index=1),
            event("content_block_start", index=2, content_block=tool),
            event("content_block_stop", index=2),
            event("content_block_start", index=3, content_block=tool),
            event(
                "content_block_delta",
                index=3,
                delta=event("input_json_delta", partial_json="{bad"),
            ),
            event("content_block_stop", index=3),
            event("content_block_start", index=4, content_block=event("thinking")),
            event("message_delta", delta=Dump(stop_reason="x"), usage=Dump(tokens=1)),
            event("ping"),
            event("unknown"),
            event("message_stop"),
        ],
        system="default system",
    )
    messages = [
        {"role": "system", "content": "dropped"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        },
        {"role": "assistant", "content": [{"type": "tool_result", "content": "r"}]},
    ]

    events = await collect(llm.chat_completion(messages))

    kinds = [e["type"] for e in events]
    assert kinds == [
        "message_start",
        "text_delta",
        "tool_use_start",
        "tool_use_complete",
        "tool_use_start",
        "tool_use_complete",
        "tool_use_start",
        "error",
        "message_delta",
        "message_stop",
    ]
    assert events[3]["data"]["input"] == {"q": 1}
    assert events[5]["data"]["input"] == {}
    converted = sent[0]["messages"]
    assert converted[0]["content"][1]["source"] == {
        "type": "base64",
        "media_type": "image/png",
        "data": "AAAA",
    }
    assert converted[1]["role"] == "user"
    assert sent[0]["system"] == "default system"


@pytest.mark.parametrize(
    ("system", "tools", "expected"),
    [("explicit", [{"name": "t"}], "explicit"), (None, None, "")],
)
async def test_claude_request_options(system, tools, expected):
    """The system prompt and tools are passed only when given."""
    llm, sent = claude_llm()

    assert await collect(llm.chat_completion(USER, system=system, tools=tools)) == []

    assert sent[0]["system"] == expected
    assert bool(sent[0]["tools"]) is bool(tools)


async def test_claude_reports_and_raises_sdk_errors():
    """SDK errors produce an error event and are re-raised."""
    llm, _ = claude_llm(error=RuntimeError("overloaded"), base_url="http://c.invalid")
    events = []

    with pytest.raises(RuntimeError):
        async for item in llm.chat_completion(USER):
            events.append(item)

    assert events == [{"type": "error", "message": "Claude API error: overloaded"}]


# Gemini


def gemini_llm(*attempts, **kwargs) -> GeminiLLM:
    """Build a real Gemini client whose model endpoint follows a script."""
    llm = GeminiLLM(llm_api_key="test-key", **kwargs)
    queue = list(attempts)

    async def generate_content_stream(**request):
        attempt = queue.pop(0)

        async def chunks():
            for item in attempt:
                if isinstance(item, Exception):
                    raise item
                yield item

        return chunks()

    llm.client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content_stream=generate_content_stream)
        )
    )
    return llm


def gemini_chunk(*parts) -> genai_types.GenerateContentResponse:
    """Build a response chunk from parts."""
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(content=genai_types.Content(parts=list(parts)))
        ]
    )


def api_error(code: int, message: str = "nope") -> genai_errors.APIError:
    """Build a provider error."""
    return genai_errors.APIError(code, {"error": {"message": message}})


async def test_gemini_tool_ids_stay_unique_across_rounds():
    """Generated IDs continue after those already in the history."""
    call = genai_types.Part(function_call=genai_types.FunctionCall(name="f", args={}))
    llm = gemini_llm([gemini_chunk(call, call)])
    history = [
        *USER,
        {
            "role": "assistant",
            "tool_calls": [{"id": "gemini-function-call-0", "function": {"name": "f"}}],
        },
        {"role": "tool", "tool_call_id": "gemini-function-call-0", "content": "r"},
    ]

    [calls] = await collect(llm.chat_completion(history))

    assert [c.id for c in calls] == [
        "gemini-function-call-1",
        "gemini-function-call-2",
    ]


async def test_gemini_skips_empty_candidates_and_late_signatures():
    """Chunks without content are ignored."""
    empty = genai_types.GenerateContentResponse()
    bare = genai_types.GenerateContentResponse(candidates=[genai_types.Candidate()])
    no_parts = genai_types.GenerateContentResponse(
        candidates=[genai_types.Candidate(content=genai_types.Content())]
    )
    signed = genai_types.Part(thought_signature=b"sig")
    call = genai_types.Part(function_call=genai_types.FunctionCall(name="f", id="x"))
    llm = gemini_llm([empty, bare, no_parts, gemini_chunk(signed, call, call)])

    [calls] = await collect(llm.chat_completion(USER))

    assert calls[0].provider_data == {"thought_signature": b"sig"}
    assert calls[1].provider_data == {}


@pytest.mark.parametrize(
    ("attempts", "kwargs"),
    [
        ([[api_error(400)]], {}),
        ([[api_error(503)]], {"fallback_models": []}),
        ([[gemini_chunk(genai_types.Part(text="a")), api_error(500)]], {}),
        ([[ValueError("boom")]], {}),
    ],
)
async def test_gemini_failures_are_marked_as_errors(attempts, kwargs):
    """Every failure path ends with a distinguishable error message."""
    llm = gemini_llm(*attempts, **kwargs)

    events = await collect(llm.chat_completion(USER))

    assert isinstance(events[-1], LLMErrorMessage)


async def test_gemini_falls_back_then_skips_the_failed_model():
    """A rate-limited model is skipped until its retry delay passes."""
    ok = [gemini_chunk(genai_types.Part(text="ok"))]
    limited = api_error(429, "Please retry in 1m2s")
    llm = gemini_llm([limited], ok, ok, model="a", fallback_models=["b", "a", " "])

    assert await collect(llm.chat_completion(USER)) == ["ok"]
    assert llm._candidate_models() == ["b"]
    assert await collect(llm.chat_completion(USER)) == ["ok"]


async def test_gemini_with_every_model_cooling_down():
    """With no model left the caller still gets an error message."""
    llm = gemini_llm(model="a", fallback_models=[])
    llm._model_retry_after["a"] = time.monotonic() + 60

    events = await collect(llm.chat_completion(USER))

    assert len(events) == 1
    assert isinstance(events[0], LLMErrorMessage)


async def test_gemini_request_preparation_failure():
    """A history that cannot be converted yields an error, not an exception."""
    llm = gemini_llm()

    events = await collect(llm.chat_completion([None]))

    assert isinstance(events[0], LLMErrorMessage)


@pytest.mark.parametrize(
    ("code", "message", "seconds"),
    [
        (404, "gone", 86400),
        (429, "no hint", 300),
        (429, "'retryDelay': '7s'", 7),
        (429, "retry in 1h0m1s", 3601),
        (429, "retry in 90h1s", 86400),
        (502, "bad gateway", 60),
        (408, "timeout", 30),
    ],
)
def test_gemini_cooldown_depends_on_the_error(code, message, seconds):
    """Each status code has its own back-off."""
    assert GeminiLLM._fallback_cooldown_seconds(api_error(code, message)) == seconds


def test_gemini_message_conversion_edge_cases():
    """Unusual history entries are converted or dropped, never fatal."""
    llm = GeminiLLM(llm_api_key="test-key", thinking_level=None)
    messages = [
        {"role": "system", "content": ["a", {"type": "text", "text": "b"}, 5]},
        {"role": "system", "content": None},
        {"role": "system", "content": 7},
        {"role": "user", "content": ""},
        {"role": "user", "content": None},
        {"role": "user", "content": 42},
        {
            "role": "user",
            "content": [
                "s",
                "",
                3,
                {"type": "text", "text": ""},
                {"type": "audio"},
                {"type": "image_url", "image_url": "data:image/png;base64,QUJD"},
                {"type": "image_url", "image_url": {"url": "http://remote"}},
                {"type": "image_url", "image_url": "data:image/png;base64,!!!"},
                {"type": "image_url"},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                "junk",
                {"function": {}},
                {
                    "function": {"name": "f", "arguments": {"a": 1}},
                    "provider_data": "bad",
                },
                {
                    "id": "i",
                    "function": {"name": "g", "arguments": "[1]"},
                    "provider_data": {"thought_signature": "text"},
                },
                {"id": "j", "function": {"name": "h", "arguments": "{bad"}},
            ],
        },
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "orphan"},
        {"role": "narrator", "content": "?"},
    ]

    contents, system = llm._convert_messages(messages, None)

    assert system == "a\nb\n\n7"
    assert [c.role for c in contents] == ["user", "user", "model", "user"]
    assert len(contents[1].parts) == 2
    args = [part.function_call.args for part in contents[2].parts]
    assert args == [{"a": 1}, {"value": [1]}, {}]
    assert contents[3].parts[0].function_response.name == "tool_result"


def test_gemini_tool_conversion():
    """Only well formed function tools become declarations."""
    assert GeminiLLM._convert_tools(None) is None
    assert GeminiLLM._convert_tools(["junk", {"function": {}}]) is None
    [tool] = GeminiLLM._convert_tools([{"function": {"name": "f"}}])
    assert tool.function_declarations[0].parameters_json_schema == {
        "type": "object",
        "properties": {},
    }


@pytest.mark.parametrize("has_aclose", [True, False])
async def test_gemini_close(has_aclose):
    """Close releases the SDK client when it can."""
    llm = GeminiLLM(llm_api_key="test-key")
    closed = []

    async def aclose():
        closed.append(True)

    aio = SimpleNamespace(aclose=aclose) if has_aclose else SimpleNamespace()
    llm.client = SimpleNamespace(aio=aio)

    await llm.close()

    assert closed == ([True] if has_aclose else [])


async def test_gemini_stream_without_aclose():
    """A stream object lacking ``aclose`` is simply left alone."""

    class Plain:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    llm = GeminiLLM(llm_api_key="test-key")

    async def generate_content_stream(**request):
        return Plain()

    llm.client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content_stream=generate_content_stream)
        )
    )

    assert await collect(llm.chat_completion(USER)) == []


# Template LLM


def template_llm(monkeypatch, handler, **kwargs):
    """Build a template client whose HTTP requests are served by ``handler``."""
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        stateless_llm_with_template.httpx,
        "AsyncClient",
        lambda **options: real_client(
            transport=httpx.MockTransport(handler), **options
        ),
    )
    return stateless_llm_with_template.AsyncLLMWithTemplate(
        model="m", base_url="http://llm.invalid/completion", **kwargs
    )


@pytest.mark.parametrize("template", ["CHATML", "LLAMA3", "ALPACA", None])
async def test_template_streams_tokens(monkeypatch, template):
    """The prompt is rendered from text content and tokens are streamed."""
    prompts = []

    def handler(request):
        prompts.append(json.loads(request.content))
        lines = [
            'data: {"content": "Hel"}',
            "",
            'data: {"content": ""}',
            'data: {"content": "lo"}',
            'data: {"content": "x", "stop": true}',
            "data: [DONE]",
            'data: {"content": "ignored"}',
        ]
        return httpx.Response(200, text="\n".join(lines))

    llm = template_llm(monkeypatch, handler, template=template, temperature=None)
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "what"}, {"type": "image_url"}],
        }
    ]

    events = await collect(llm.chat_completion(messages, system="be brief"))

    assert events == ["Hel", "lo"]
    assert "what" in prompts[0]["prompt"]
    assert "image_url" not in prompts[0]["prompt"]
    assert prompts[0]["temperature"] == 1.0


async def test_template_stops_at_end_of_turn_token(monkeypatch):
    """The template's end token ends the reply."""

    def handler(request):
        return httpx.Response(
            200,
            text='{"content": "a"}\n{"content": "<|im_end|>"}\n{"content": "b"}',
        )

    llm = template_llm(monkeypatch, handler)

    assert await collect(llm.chat_completion(USER)) == ["a"]


async def test_template_http_error_is_reported(monkeypatch):
    """An HTTP error status becomes an error message."""
    llm = template_llm(monkeypatch, lambda request: httpx.Response(500))

    [event_] = await collect(llm.chat_completion([{"role": "user", "content": None}]))

    assert isinstance(event_, LLMErrorMessage)


def test_template_rejects_unknown_name(monkeypatch):
    """A typo in the template name fails at start-up."""
    with pytest.raises(ValueError, match="Unknown prompt template"):
        template_llm(monkeypatch, None, template="NOPE")


# Ollama


@pytest.fixture
def ollama_network(monkeypatch):
    """Capture Ollama HTTP calls and exit hooks."""
    network = SimpleNamespace(posts=[], hooks=[], error=None)

    def post(url, json, timeout):
        network.posts.append((url, json, timeout))
        if network.error:
            raise network.error

    monkeypatch.setattr(ollama_llm.requests, "post", post)
    monkeypatch.setattr(
        ollama_llm.atexit, "register", lambda *hook: network.hooks.append(hook)
    )
    monkeypatch.setattr(ollama_llm, "_exit_unloads", set())
    return network


def make_ollama(**kwargs):
    """Create a client and wait for its background preload."""
    llm = ollama_llm.OllamaLLM(
        model="llama", base_url="http://ollama.invalid/v1/", **kwargs
    )
    llm._preload_thread.join()
    return llm


def test_ollama_preloads_once_and_unloads_once(ollama_network):
    """Preload, a single exit hook per model, and an idempotent cleanup."""
    first = make_ollama()
    make_ollama()

    url, body, timeout = ollama_network.posts[0]
    assert url == "http://ollama.invalid/api/chat"
    assert body == {"model": "llama", "keep_alive": -1}
    assert timeout
    assert len(ollama_network.hooks) == 1

    first.cleanup()
    first.cleanup()
    hook, *args = ollama_network.hooks[0]
    hook(*args)

    unloads = [p for p in ollama_network.posts if p[1]["keep_alive"] == 0]
    assert len(unloads) == 2


def test_ollama_that_keeps_its_model_loaded(ollama_network):
    """Without ``unload_at_exit`` nothing is unloaded."""
    llm = make_ollama(unload_at_exit=False)

    llm.cleanup()

    assert ollama_network.hooks == []
    assert len(ollama_network.posts) == 1


@pytest.mark.parametrize(
    "error", [requests.exceptions.ConnectionError("down"), ValueError("odd")]
)
def test_ollama_server_failures_are_not_fatal(ollama_network, error):
    """A missing Ollama server does not break construction."""
    ollama_network.error = error

    llm = make_ollama()

    assert llm.model == "llama"


def test_ollama_unload_failure_is_logged_only(ollama_network):
    """An unreachable server at exit is ignored."""
    ollama_network.error = requests.exceptions.Timeout("slow")

    ollama_llm._unload_model("http://ollama.invalid", "llama")

    assert len(ollama_network.posts) == 1


def test_ollama_constructor_does_not_wait_for_the_server(monkeypatch):
    """A slow server must not block the caller, which is the event loop."""
    release = threading.Event()
    monkeypatch.setattr(
        ollama_llm.requests, "post", lambda *args, **kwargs: release.wait(10)
    )

    llm = ollama_llm.OllamaLLM(
        model="slow", base_url="http://ollama.invalid", unload_at_exit=False
    )

    assert llm._preload_thread.is_alive()
    release.set()
    llm._preload_thread.join()


# llama.cpp


@pytest.fixture
def llama_module(monkeypatch):
    """Import the llama.cpp client against a fake ``llama_cpp`` package."""

    class FakeLlama:
        chunks: list = []
        threads: list = []
        active = 0
        peak = 0

        def __init__(self, model_path, **kwargs):
            if model_path == "missing":
                raise ValueError("no such model")

        def create_chat_completion(self, messages, stream):
            self.messages = messages

            def generate():
                FakeLlama.active += 1
                FakeLlama.peak = max(FakeLlama.peak, FakeLlama.active)
                for item in FakeLlama.chunks:
                    time.sleep(0.01)
                    FakeLlama.threads.append(threading.current_thread().name)
                    yield item
                FakeLlama.active -= 1

            return generate()

    fake = python_types.ModuleType("llama_cpp")
    fake.Llama = FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    name = "src.open_llm_vtuber.agent.stateless_llm.llama_cpp_llm"
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


def delta(content):
    """Build a llama.cpp chunk."""
    return {"choices": [{"delta": {"content": content}}]}


async def test_llama_cpp_generates_off_the_event_loop(llama_module):
    """Tokens are computed on one worker thread, one generation at a time."""
    llama_module.Llama.chunks = [delta("a"), {"choices": []}, delta(""), delta("b")]
    llm = llama_module.LLM(model_path="model.gguf")

    first, second = await asyncio.gather(
        collect(llm.chat_completion(USER, system="s")),
        collect(llm.chat_completion(USER)),
    )

    assert first == second == ["a", "b"]
    assert llama_module.Llama.peak == 1
    assert len(set(llama_module.Llama.threads)) == 1
    assert llama_module.Llama.threads[0].startswith("llama")


async def test_llama_cpp_errors_propagate(llama_module):
    """Load and generation failures are raised to the caller."""
    with pytest.raises(ValueError):
        llama_module.LLM(model_path="missing")
    llm = llama_module.LLM(model_path="model.gguf")
    llama_module.Llama.chunks = [None]

    with pytest.raises(AttributeError):
        await collect(llm.chat_completion(USER))


# Factory and keys


@pytest.mark.parametrize(
    ("provider", "type_name"),
    [
        ("openai_llm", "openai_compatible_llm"),
        ("openai_compatible_llm", "openai_compatible_llm"),
        ("zhipu_llm", "openai_compatible_llm"),
        ("deepseek_llm", "openai_compatible_llm"),
        ("groq_llm", "openai_compatible_llm"),
        ("mistral_llm", "openai_compatible_llm"),
        ("lmstudio_llm", "openai_compatible_llm"),
        ("windsurf_llm", "openai_compatible_llm"),
        ("gemini_llm", "gemini_llm"),
        ("claude_llm", "claude_llm"),
        ("stateless_llm_with_template", "stateless_llm_with_template"),
        ("ollama_llm", "ollama_llm"),
        ("llama_cpp_llm", "llama_cpp_llm"),
    ],
)
def test_factory_builds_each_provider(
    provider, type_name, ollama_network, llama_module
):
    """Every configured provider maps to its client."""
    llm = stateless_llm_factory.LLMFactory.create_llm(
        provider,
        model="m",
        model_path="model.gguf",
        base_url="http://llm.invalid/v1",
        llm_api_key="key",
        temperature=0.5,
        thinking_level="low",
        template="CHATML",
    )

    assert type(llm).__module__.endswith(type_name)
    assert isinstance(llm, StatelessLLMInterface)
    if provider == "stateless_llm_with_template":
        assert llm.temperature == 0.5
    if provider == "ollama_llm":
        llm._preload_thread.join()


def test_factory_rejects_unknown_provider():
    """A typo in the provider name fails."""
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        stateless_llm_factory.LLMFactory.create_llm("nope")


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("real-key", "real-key"),
        ("${OPENAI_API_KEY}", "from-env"),
        ("changeme", "from-env"),
        (None, "from-env"),
    ],
)
def test_api_key_placeholders_fall_back_to_environment(
    monkeypatch, configured, expected
):
    """Only placeholders are replaced by environment values."""
    monkeypatch.setenv("FIRST_KEY", "")
    monkeypatch.setenv("SECOND_KEY", "from-env")

    assert resolve_api_key(configured, ["FIRST_KEY", "SECOND_KEY"]) == expected


def test_api_key_placeholder_without_environment(monkeypatch):
    """With nothing to fall back to, the configured value is kept."""
    monkeypatch.delenv("FIRST_KEY", raising=False)

    assert resolve_api_key("changeme", ["FIRST_KEY"]) == "changeme"


async def test_interface_default_is_abstract():
    """The abstract method raises for implementations that call it."""

    class Incomplete(StatelessLLMInterface):
        async def chat_completion(self, messages, system=None):
            await StatelessLLMInterface.chat_completion(self, messages, system)

    with pytest.raises(NotImplementedError):
        await Incomplete().chat_completion(USER)
