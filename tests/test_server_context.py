"""Service context: engine lifecycle, per-client state and config switching.

Only the model-backed factories and MCP processes are replaced; configuration,
Live2D lookup, prompt construction and YAML handling are the real code.
"""

import json
from types import SimpleNamespace

import pytest
import yaml

from src.open_llm_vtuber import service_context as module
from src.open_llm_vtuber.config_manager.agent import MCPToolPolicy
from src.open_llm_vtuber.service_context import ServiceContext, deep_merge
from tests.support.harness import FakeAgent, FakeASR, FakeTTS, build_config


class Agent(FakeAgent):
    """A closable agent that records how sessions were derived from it."""

    def __init__(self, fail_close: bool = False) -> None:
        self.closed = 0
        self.fail_close = fail_close
        self.sessions = []

    def new_session(self, *, tool_manager=None, tool_executor=None):
        self.sessions.append((tool_manager, tool_executor))
        return Agent()

    async def close(self) -> None:
        self.closed += 1
        if self.fail_close:
            raise RuntimeError("close failed")


class Vad:
    def new_session(self) -> "Vad":
        return Vad()


class McpClient:
    created: list = []

    def __init__(self, registry, send_text, client_uid) -> None:
        self.closed = False
        self.fail_close = False
        McpClient.created.append(self)

    async def aclose(self) -> None:
        self.closed = True
        if self.fail_close:
            raise RuntimeError("close failed")


class Adapter:
    bundle = ("mcp prompt", [{"o": 1}], [{"c": 1}], {})
    error: Exception | None = None

    def __init__(self, server_registery=None) -> None:
        self.requested = []

    async def get_tool_bundle(self, servers, policy=None):
        self.requested.append(servers)
        self.policy = policy
        if Adapter.error:
            raise Adapter.error
        return Adapter.bundle


@pytest.fixture
def engines(project_dir, monkeypatch):
    """Replace the model factories and record what they were asked to build."""
    built = SimpleNamespace(asr=[], tts=[], vad=[], agent=[], translator=[])
    built.agent_error = None

    def factory(log, make):
        def build(*args, **kwargs):
            log.append(args[0] if args else kwargs)
            return make()

        return build

    def agent(**kwargs):
        if built.agent_error:
            raise built.agent_error
        built.agent.append(kwargs)
        return Agent()

    monkeypatch.setattr(
        module.ASRFactory, "get_asr_system", factory(built.asr, FakeASR)
    )
    monkeypatch.setattr(
        module.TTSFactory, "get_tts_engine", factory(built.tts, FakeTTS)
    )
    monkeypatch.setattr(module.VADFactory, "get_vad_engine", factory(built.vad, Vad))
    monkeypatch.setattr(module.AgentFactory, "create_agent", agent)
    monkeypatch.setattr(
        module.TranslateFactory, "get_translator", factory(built.translator, object)
    )
    monkeypatch.setattr(module, "ServerRegistry", lambda: SimpleNamespace())
    monkeypatch.setattr(module, "ToolAdapter", Adapter)
    monkeypatch.setattr(module, "MCPClient", McpClient)
    McpClient.created = []
    Adapter.error = None
    return built


def _config(**changes):
    config = build_config(12393)
    character = config.character_config
    for name, value in changes.items():
        setattr(character, name, value)
    return config


def _with_tools(config, servers=("time",)):
    settings = config.character_config.agent_config.agent_settings.basic_memory_agent
    settings.use_mcpp = True
    settings.mcp_enabled_servers = list(servers)
    return config


@pytest.mark.asyncio
async def test_first_load_builds_every_engine_once(engines) -> None:
    context = ServiceContext()
    assert "Not Loaded" in str(context)
    config = _config()

    await context.load_from_config(config)
    await context.load_from_config(config)

    assert len(engines.asr) == len(engines.tts) == len(engines.agent) == 1
    assert context.config is config
    assert context.live2d_model.live2d_model_name == "mao_pro"
    assert engines.agent[0]["system_prompt"].startswith(
        config.character_config.persona_prompt
    )
    description = str(context)
    assert "FakeASR" in description and "MCP Enabled: No" in description


@pytest.mark.asyncio
async def test_secrets_are_not_printed(engines) -> None:
    context = ServiceContext()
    config = _config()
    llm = config.character_config.agent_config.llm_configs.openai_llm
    llm.llm_api_key = "sk-very-secret"

    await context.load_from_config(config)

    assert "sk-very-secret" not in str(context)


@pytest.mark.asyncio
async def test_changing_character_rebuilds_the_agent_and_forgets_history(
    engines,
) -> None:
    context = ServiceContext()
    await context.load_from_config(_config())
    first = context.agent_engine
    context.history_uid = "abc"

    await context.load_from_config(
        _config(conf_uid="other", persona_prompt="Another persona.")
    )

    assert context.agent_engine is not first
    assert first.closed == 1
    assert context.history_uid == ""
    assert len(engines.asr) == 1


@pytest.mark.asyncio
async def test_failed_load_keeps_the_previous_character(engines) -> None:
    context = ServiceContext()
    await context.load_from_config(_config())
    before = (context.agent_engine, context.asr_engine, context.history_uid)
    persona = context.character_config.persona_prompt

    engines.agent_error = RuntimeError("bad llm")
    changed = _config(persona_prompt="New.")
    changed.character_config.tts_config.tts_model = "edge_tts"
    with pytest.raises(RuntimeError, match="bad llm"):
        await context.load_from_config(changed)

    assert (context.agent_engine, context.asr_engine, context.history_uid) == before
    assert context.character_config.persona_prompt == persona
    assert context.agent_engine.closed == 0


@pytest.mark.asyncio
async def test_agent_built_by_a_failing_load_is_closed(engines, monkeypatch) -> None:
    context = ServiceContext()
    await context.load_from_config(_config())
    built = []

    def create(**kwargs):
        built.append(Agent())
        return built[-1]

    def broken(config):
        raise RuntimeError("translator")

    monkeypatch.setattr(module.AgentFactory, "create_agent", create)
    monkeypatch.setattr(context, "init_translate", broken)
    with pytest.raises(RuntimeError, match="translator"):
        await context.load_from_config(_config(persona_prompt="New."))

    assert built[0].closed == 1


@pytest.mark.asyncio
async def test_system_voice_is_initialised_on_the_calling_thread(
    engines, monkeypatch
) -> None:
    import threading

    threads = []

    def build(*args, **kwargs):
        threads.append(threading.current_thread())
        return FakeTTS()

    monkeypatch.setattr(module.TTSFactory, "get_tts_engine", build)
    config = _config()
    config.character_config.tts_config.tts_model = "pyttsx3_tts"
    config.character_config.tts_config.pyttsx3_tts = SimpleNamespace(
        model_dump=lambda: {}
    )

    await ServiceContext().load_from_config(config)

    assert threads == [threading.current_thread()]


@pytest.mark.asyncio
async def test_vad_can_be_enabled_reused_and_disabled(engines) -> None:
    context = ServiceContext()
    enabled = _config()
    enabled.character_config.vad_config.vad_model = "silero_vad"
    disabled = _config()
    disabled.character_config.vad_config.vad_model = None

    await context.load_from_config(enabled)
    await context.load_from_config(enabled)
    assert len(engines.vad) == 1

    await context.load_from_config(disabled)
    assert context.vad_engine is None
    assert context.character_config.vad_config.vad_model is None


def test_translator_is_built_only_when_enabled_or_changed(engines) -> None:
    context = ServiceContext()
    context.character_config = _config().character_config
    settings = _config().character_config.tts_preprocessor_config.translator_config

    settings.translate_audio = True
    settings.translate_provider = "deeplx"
    context.init_translate(settings)
    context.init_translate(settings)
    assert len(engines.translator) == 1

    off = settings.model_copy(deep=True)
    off.translate_audio = False
    context.init_translate(off)
    assert context.translate_engine is None


def test_unknown_live2d_model_is_tolerated(project_dir) -> None:
    context = ServiceContext()
    context.character_config = _config().character_config

    context.init_live2d("missing")

    assert context.live2d_model is None


@pytest.mark.asyncio
async def test_prompt_skips_expressions_without_a_model(project_dir) -> None:
    context = ServiceContext()
    context.system_config = _config().system_config
    context.system_config.tool_prompts = {
        "live2d_expression_prompt": "live2d_expression_prompt",
        "group_conversation_prompt": "group_conversation_prompt",
        "proactive_speak_prompt": "proactive_speak_prompt",
        "mcp_prompt": "mcp_prompt",
    }

    assert await context.construct_system_prompt("persona") == "persona"


@pytest.mark.asyncio
async def test_tools_are_discovered_once_and_shared_with_sessions(engines) -> None:
    default = ServiceContext()
    config = _with_tools(_config())
    await default.load_from_config(config)

    assert default.mcp_prompt == "mcp prompt"
    assert default.tool_executor is not None
    assert "MCP Enabled: Yes" in str(default)

    session = ServiceContext()
    await session.load_cache(
        config=config,
        system_config=config.system_config,
        character_config=config.character_config,
        live2d_model=default.live2d_model,
        asr_engine=default.asr_engine,
        tts_engine=default.tts_engine,
        vad_engine=Vad(),
        agent_engine=default.agent_engine,
        translate_engine=None,
        mcp_server_registery=default.mcp_server_registery,
        tool_adapter=default.tool_adapter,
        tool_manager=default.tool_manager,
        mcp_prompt=default.mcp_prompt,
    )

    assert default.tool_adapter.requested == [["time"]]
    assert session.tool_manager is default.tool_manager
    assert session.agent_engine is not default.agent_engine
    assert default.agent_engine.sessions[0][0] is default.tool_manager

    await session.close()
    assert session.agent_engine.closed == 1  # its own clone
    assert default.agent_engine.closed == 0
    await default.close()
    await default.close()
    assert default.agent_engine.closed == 1
    assert all(client.closed for client in McpClient.created)


@pytest.mark.asyncio
async def test_reload_replaces_the_tool_client(engines) -> None:
    context = ServiceContext()
    await context.load_from_config(_with_tools(_config()))
    first = context.mcp_client

    await context.load_from_config(
        _with_tools(_config(persona_prompt="New."), servers=("search",))
    )

    assert first.closed
    assert context.mcp_client is not first and not context.mcp_client.closed


@pytest.mark.asyncio
async def test_failed_reload_keeps_the_old_tool_client(engines) -> None:
    context = ServiceContext()
    await context.load_from_config(_with_tools(_config()))
    first = context.mcp_client

    engines.agent_error = RuntimeError("bad llm")
    with pytest.raises(RuntimeError):
        await context.load_from_config(_with_tools(_config(persona_prompt="New.")))

    assert context.mcp_client is first and not first.closed
    assert McpClient.created[-1].closed


@pytest.mark.asyncio
async def test_tool_setup_problems_are_contained(engines) -> None:
    context = ServiceContext()

    await context._init_mcp_components(True, [])
    assert context.mcp_client is None

    await context._init_mcp_components(True, ["time"])
    assert context.mcp_prompt == "[Error: ToolAdapter not initialized]"

    context.tool_adapter = Adapter()
    Adapter.error = RuntimeError("server crashed")
    await context._init_mcp_components(True, ["time"])
    assert context.mcp_prompt.startswith("[Error constructing")
    assert context.tool_executor is None

    context.mcp_client.fail_close = True
    await context._init_mcp_components(False, [])
    assert context.mcp_client is None


@pytest.mark.asyncio
async def test_close_reports_but_survives_agent_errors() -> None:
    context = ServiceContext()
    context.agent_engine, context._owns_agent = Agent(fail_close=True), True

    await context.close()
    await context._close_agent(object())

    assert context._owns_agent is False


@pytest.mark.asyncio
async def test_load_cache_requires_configuration() -> None:
    context = ServiceContext()
    empty = dict.fromkeys(
        (
            "config",
            "live2d_model",
            "asr_engine",
            "tts_engine",
            "vad_engine",
            "agent_engine",
            "translate_engine",
        )
    )
    with pytest.raises(ValueError, match="character_config"):
        await context.load_cache(system_config=1, character_config=None, **empty)
    with pytest.raises(ValueError, match="system_config"):
        await context.load_cache(system_config=None, character_config=1, **empty)


class Socket:
    def __init__(self) -> None:
        self.sent = []

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))


@pytest.fixture
def loaded(engines, project_dir):
    async def load():
        context = ServiceContext()
        await context.load_from_config(_config())
        return context

    return load


def _write(path, data) -> None:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.mark.asyncio
async def test_switching_to_an_alternative_and_back(loaded, project_dir) -> None:
    context = await loaded()
    _write(
        project_dir / "characters" / "alt.yaml",
        {"character_config": {"conf_name": "Alt", "conf_uid": "alt"}},
    )
    socket = Socket()

    await context.handle_config_switch(socket, "alt.yaml")
    await context.handle_config_switch(socket, "conf.yaml")

    assert [m["type"] for m in socket.sent] == [
        "set-model-and-conf",
        "config-switched",
    ] * 2
    assert socket.sent[0]["conf_name"] == "Alt"
    assert context.character_config.conf_name != "Alt"


@pytest.mark.asyncio
async def test_switching_without_a_live2d_model(loaded, project_dir) -> None:
    context = await loaded()
    context.live2d_model = None
    _write(
        project_dir / "characters" / "alt.yaml",
        {"character_config": {"conf_uid": "alt", "live2d_model_name": "missing"}},
    )
    socket = Socket()

    await context.handle_config_switch(socket, "alt.yaml")

    assert socket.sent[0]["model_info"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "content", "reason"),
    [
        ("../conf.yaml", None, "Invalid configuration file path"),
        ("notes.txt", None, "Invalid configuration file path"),
        ("missing.yaml", None, "missing.yaml"),
        ("empty.yaml", {"character_config": {}}, None),
        ("bad.yaml", {"character_config": {"tts_config": 5}}, "see the server log"),
    ],
)
async def test_bad_switch_requests_leave_the_character_alone(
    loaded, project_dir, name, content, reason
) -> None:
    context = await loaded()
    before = context.character_config.conf_uid
    if content is not None:
        _write(project_dir / "characters" / name, content)
    socket = Socket()

    await context.handle_config_switch(socket, name)

    assert context.character_config.conf_uid == before
    if reason:
        assert socket.sent[-1]["type"] == "error"
        assert reason in socket.sent[-1]["message"]


@pytest.mark.asyncio
async def test_switching_to_an_empty_base_config_is_an_error(
    loaded, project_dir
) -> None:
    context = await loaded()
    _write(project_dir / "conf.yaml", {"system_config": {}})
    socket = Socket()

    await context.handle_config_switch(socket, "conf.yaml")

    assert "Failed to load" in socket.sent[-1]["message"]


def test_deep_merge_overrides_leaves_without_touching_the_base() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 3}

    assert deep_merge(base, {"a": {"b": 9}, "d": {"e": 1}}) == {
        "a": {"b": 9, "c": 2},
        "d": {"e": 1},
    }
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


@pytest.mark.asyncio
async def test_existing_registry_and_default_avatar_are_reused(engines) -> None:
    context = ServiceContext()
    registry = SimpleNamespace()
    context.mcp_server_registery = registry
    await context.load_from_config(_with_tools(_config()))
    assert context.mcp_server_registery is registry

    await context.init_agent(
        context.character_config.agent_config, "Persona without an avatar."
    )

    assert engines.agent[-1]["character_avatar"] == (
        context.character_config.avatar or ""
    )


@pytest.mark.asyncio
async def test_a_shared_agent_is_not_closed_by_the_session(engines) -> None:
    class Stateless(Agent):
        def new_session(self, *, tool_manager=None, tool_executor=None):
            return self

    shared = Stateless()
    config = _config()
    session = ServiceContext()
    await session.load_cache(
        config=config,
        system_config=config.system_config,
        character_config=config.character_config,
        live2d_model=None,
        asr_engine=None,
        tts_engine=None,
        vad_engine=None,
        agent_engine=shared,
        translate_engine=None,
    )

    await session.close()

    assert shared.closed == 0


async def test_tool_policy_reaches_discovery_and_execution(engines):
    config = _with_tools(_config())
    settings = config.character_config.agent_config.agent_settings.basic_memory_agent
    settings.mcp_tool_policy = MCPToolPolicy(default="deny")
    context = ServiceContext()

    await context.load_from_config(config)

    assert context.tool_adapter.policy.default == "deny"
    assert context.tool_executor._policy.default == "deny"
