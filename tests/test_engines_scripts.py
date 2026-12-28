"""The live bridge launch scripts."""

import asyncio
import importlib.util
import runpy
import sys
from pathlib import Path

import pytest

from src.open_llm_vtuber.config_manager import utils as config_utils
from src.open_llm_vtuber.live import bilibili_live, kick_live, youtube_live
from tests.test_engines_helpers import Recorder

ROOT = Path(__file__).resolve().parents[1]

PLATFORMS = {
    "bilibili": (bilibili_live, "BiliBiliLivePlatform"),
    "youtube": (youtube_live, "YouTubeLivePlatform"),
    "kick": (kick_live, "KickLivePlatform"),
}


@pytest.fixture
def config(monkeypatch):
    """The default configuration, fed to the scripts instead of conf.yaml."""
    data = config_utils.read_yaml(str(ROOT / "config_templates" / "conf.default.yaml"))
    data["system_config"] |= {"port": 4321, "host": "0.0.0.0", "enable_proxy": True}
    data["live_config"] = {
        "bilibili_live": {"room_ids": [5], "sessdata": "s"},
        "youtube_live": {"video_ids": ["v"], "api_key": "yt-key"},
        "kick_live": {
            "channel_slugs": ["c"],
            "client_id": "cid",
            "client_secret": "csecret",
        },
    }
    monkeypatch.setattr(sys, "path", list(sys.path))
    for variable in ("YOUTUBE_API_KEY", "KICK_CLIENT_ID", "KICK_CLIENT_SECRET"):
        monkeypatch.delenv(variable, raising=False)
    paths = []

    def read_yaml(path):
        paths.append(path)
        return data

    monkeypatch.setattr(config_utils, "read_yaml", read_yaml)
    yield data
    assert all(Path(path) == ROOT / "conf.yaml" for path in paths)


class _Platform:
    """Records how a script constructed its platform."""

    def __init__(self, error: Exception | None = None):
        self.created = []
        self.runs = 0
        self.error = error

    def __call__(self, **kwargs):
        self.created.append(kwargs)
        if self.error:
            raise self.error
        return self

    async def run(self):
        self.runs += 1


def _script(monkeypatch, name, platform=None):
    """Import a script with its platform class replaced."""
    platform = platform or _Platform()
    module, class_name = PLATFORMS[name]
    monkeypatch.setattr(module, class_name, platform)
    path = ROOT / "scripts" / f"run_{name}_live.py"
    spec = importlib.util.spec_from_file_location(f"run_{name}_live", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    warnings = Recorder()
    errors = Recorder()
    monkeypatch.setattr(script.logger, "warning", warnings)
    monkeypatch.setattr(script.logger, "error", errors)
    script.warnings, script.errors = warnings, errors
    return script, platform


def _messages(recorder: Recorder) -> str:
    return " ".join(str(args[0]) for args, _ in recorder.calls)


@pytest.mark.parametrize("name", PLATFORMS)
async def test_scripts_use_the_configured_server_port(monkeypatch, config, name):
    script, platform = _script(monkeypatch, name)

    await script.main()

    assert platform.runs == 1
    assert platform.created[0]["proxy_url"] == "ws://localhost:4321/proxy-ws"
    assert script.warnings.calls == []


@pytest.mark.parametrize("name", PLATFORMS)
async def test_scripts_warn_when_the_proxy_is_disabled(monkeypatch, config, name):
    config["system_config"]["enable_proxy"] = False
    script, platform = _script(monkeypatch, name)

    await script.main()

    assert "enable_proxy" in _messages(script.warnings)
    assert platform.runs == 1


@pytest.mark.parametrize(
    "name, section, key, message",
    [
        ("bilibili", "bilibili_live", "room_ids", "room IDs"),
        ("youtube", "youtube_live", "video_ids", "video IDs"),
        ("youtube", "youtube_live", "api_key", "API key"),
        ("kick", "kick_live", "channel_slugs", "channel slugs"),
        ("kick", "kick_live", "client_id", "credentials"),
        ("kick", "kick_live", "client_secret", "credentials"),
    ],
)
async def test_scripts_report_missing_settings(
    monkeypatch, config, name, section, key, message
):
    config["live_config"][section][key] = [] if key.endswith("s") else ""
    script, platform = _script(monkeypatch, name)

    await script.main()

    assert platform.created == []
    assert message in _messages(script.errors)


@pytest.mark.parametrize("configured", ["", "${YOUTUBE_API_KEY}"])
async def test_youtube_key_falls_back_to_the_environment(
    monkeypatch, config, configured
):
    config["live_config"]["youtube_live"]["api_key"] = configured
    script, platform = _script(monkeypatch, "youtube")
    monkeypatch.setenv("YOUTUBE_API_KEY", "from-env")

    await script.main()

    assert platform.created[0]["api_key"] == "from-env"


async def test_kick_credentials_fall_back_to_the_environment(monkeypatch, config):
    config["live_config"]["kick_live"] |= {
        "client_id": "${KICK_CLIENT_ID}",
        "client_secret": "",
    }
    script, platform = _script(monkeypatch, "kick")
    monkeypatch.setenv("KICK_CLIENT_ID", "env-id")
    monkeypatch.setenv("KICK_CLIENT_SECRET", "env-secret")

    await script.main()

    created = platform.created[0]
    assert (created["client_id"], created["client_secret"]) == (
        "env-id",
        "env-secret",
    )
    assert created["webhook_port"] == 8765


@pytest.mark.parametrize(
    "error, message",
    [
        (ImportError("no blivedm"), "no blivedm"),
        (RuntimeError("boom"), "Error starting"),
    ],
)
async def test_bilibili_script_logs_startup_failures(
    monkeypatch, config, error, message
):
    script, _ = _script(monkeypatch, "bilibili", _Platform(error))

    await script.main()

    assert message in _messages(script.errors)


@pytest.mark.parametrize("name", PLATFORMS)
def test_scripts_exit_quietly_on_ctrl_c(monkeypatch, config, name):
    interrupted = []

    def run(coroutine):
        coroutine.close()
        interrupted.append(True)
        raise KeyboardInterrupt

    monkeypatch.setattr(asyncio, "run", run)

    runpy.run_path(str(ROOT / "scripts" / f"run_{name}_live.py"), run_name="__main__")

    assert interrupted == [True]
