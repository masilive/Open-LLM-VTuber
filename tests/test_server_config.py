"""Configuration files, Live2D model lookup and the server entry point."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from loguru import logger
from pydantic import ValidationError

from src.open_llm_vtuber import live2d_model
from src.open_llm_vtuber.config_manager import utils as config_utils
from src.open_llm_vtuber.config_manager.system import SystemConfig
from src.open_llm_vtuber.live2d_model import Live2dModel
from src.open_llm_vtuber.utils import single_instance

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def log_lines():
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG")
    yield lines
    try:
        logger.remove(sink)
    except ValueError:
        pass  # the code under test reconfigured logging


def test_read_yaml_substitutes_environment_variables(tmp_path, monkeypatch) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("key: ${VT_TEST_KEY}\nother: ${VT_UNSET}\n", encoding="utf-8")
    monkeypatch.setenv("VT_TEST_KEY", "value")
    monkeypatch.delenv("VT_UNSET", raising=False)

    assert config_utils.read_yaml(str(path)) == {
        "key": "value",
        "other": "${VT_UNSET}",
    }


def test_read_yaml_failures(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        config_utils.read_yaml(str(tmp_path / "none.yaml"))
    (tmp_path / "empty.yaml").write_bytes(b"")
    with pytest.raises(IOError):
        config_utils.read_yaml(str(tmp_path / "empty.yaml"))
    (tmp_path / "bad.yaml").write_text("a: [1", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        config_utils.read_yaml(str(tmp_path / "bad.yaml"))


def test_text_files_in_other_encodings(tmp_path, monkeypatch) -> None:
    load = config_utils.load_text_file_with_guess_encoding
    path = tmp_path / "t.txt"
    path.write_bytes("配置".encode("gbk"))
    assert load(str(path)) == "配置"

    path.write_bytes("hello".encode("utf-16"))
    assert load(str(path)) == "hello"

    monkeypatch.setattr(config_utils.chardet, "detect", lambda _: {"encoding": None})
    assert load(str(path)) is None

    def explode(_):
        raise RuntimeError("detector")

    monkeypatch.setattr(config_utils.chardet, "detect", explode)
    assert load(str(path)) is None


def test_validation_errors_do_not_log_secrets(log_lines) -> None:
    data = {"system_config": {"llm_api_key": "sk-secret"}, "character_config": {}}

    with pytest.raises(ValidationError):
        config_utils.validate_config(data)

    assert "sk-secret" not in "".join(log_lines)


def test_port_range_is_enforced(project_dir) -> None:
    data = config_utils.read_yaml("conf.yaml")["system_config"]
    assert SystemConfig(**data).allowed_origins == []
    for port in (-1, 70000):
        with pytest.raises(ValidationError, match="Port"):
            SystemConfig(**{**data, "port": port})


def test_save_config_round_trip_and_errors(project_dir, monkeypatch) -> None:
    config = config_utils.validate_config(config_utils.read_yaml("conf.yaml"))
    config_utils.save_config(config, "saved.yaml")
    assert config_utils.read_yaml("saved.yaml")["system_config"]["port"] == 12393

    def explode(*args, **kwargs):
        raise yaml.YAMLError("disk")

    monkeypatch.setattr(config_utils.yaml, "dump", explode)
    with pytest.raises(yaml.YAMLError, match="Error writing"):
        config_utils.save_config(config, "saved.yaml")


def test_alternative_configs_are_listed_by_relative_name(project_dir) -> None:
    folder = project_dir / "characters"
    (folder / "nested").mkdir()
    (folder / "a.yaml").write_text(
        "character_config:\n  conf_name: Alpha\n", encoding="utf-8"
    )
    (folder / "nested" / "b.yaml").write_text("x: 1\n", encoding="utf-8")
    (folder / "broken.yaml").write_text("a: [1", encoding="utf-8")
    (folder / "notes.txt").write_text("x", encoding="utf-8")

    configs = {
        c["filename"]: c["name"]
        for c in config_utils.scan_config_alts_directory(str(folder))
    }

    assert configs.pop("conf.yaml")
    assert configs == {
        "a.yaml": "Alpha",
        "broken.yaml": "broken.yaml",
        "nested/b.yaml": "nested/b.yaml",
    }


def test_backgrounds_are_listed_with_their_subfolder(project_dir) -> None:
    folder = project_dir / "backgrounds"
    (folder / "city").mkdir()
    for name in ("a.JPG", "city/night.png", "readme.md"):
        (folder / name).write_bytes(b"x")

    assert sorted(config_utils.scan_bg_directory()) == ["a.JPG", "city/night.png"]


@pytest.fixture
def model_dict(tmp_path) -> Path:
    path = tmp_path / "model_dict.json"
    path.write_text(
        json.dumps([{"name": "m", "emotionMap": {"Joy": 1, "anger": 2}}]),
        encoding="utf-8",
    )
    return path


def test_emotions_are_extracted_and_removed(model_dict) -> None:
    model = Live2dModel("m", str(model_dict))

    assert model.emo_str == "[joy], [anger],"
    assert model.extract_emotion("[JOY] hi [anger] [nope] [") == [1, 2]
    assert model.remove_emotion_keywords("İ [JoY]a[anger] [jo[joy]y] b") == "İ a  b"


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (None, FileNotFoundError),
        (b"{not json", json.JSONDecodeError),
        (b"[]", KeyError),
    ],
)
def test_unusable_model_dictionaries(tmp_path, content, error) -> None:
    path = tmp_path / "model_dict.json"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(error):
        Live2dModel("m", str(path))


def test_model_dictionary_encodings(model_dict, monkeypatch) -> None:
    text = model_dict.read_text(encoding="utf-8")
    model_dict.write_bytes(text.encode("utf-16"))
    assert Live2dModel("m", str(model_dict)).emo_map["joy"] == 1

    for detected in ({"encoding": None}, {"encoding": "ascii"}):
        monkeypatch.setattr(live2d_model.chardet, "detect", lambda _: detected)
        with pytest.raises(UnicodeError):
            Live2dModel("m", str(model_dict))

    def explode(_):
        raise RuntimeError("detector")

    monkeypatch.setattr(live2d_model.chardet, "detect", explode)
    with pytest.raises(UnicodeError):
        Live2dModel("m", str(model_dict))


def test_unexpected_read_errors_are_reraised(tmp_path) -> None:
    with pytest.raises(OSError):
        Live2dModel("m", str(tmp_path))  # a directory


# ---- run_server.py -------------------------------------------------------


@pytest.fixture
def entry(project_dir, monkeypatch):
    """Import run_server and keep its global side effects inside the test."""
    for name in ("HF_HOME", "MODELSCOPE_CACHE", "HF_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    import run_server

    # Never the machine-wide lock: a running server would fail these tests.
    monkeypatch.setattr(
        single_instance, "default_lock_path", lambda: project_dir / "server.lock"
    )
    monkeypatch.setattr(run_server.atexit, "register", lambda *_: None)
    (project_dir / "pyproject.toml").write_text(
        '[project]\nversion = "9.9.9"\n', encoding="utf-8"
    )
    yield run_server
    logger.remove()
    logger.add(sys.stderr)


class Server:
    """Stands in for WebSocketServer so no engine is loaded."""

    fail = False
    started: list = []

    def __init__(self, config) -> None:
        self.app = object()

    async def initialize(self) -> None:
        if Server.fail:
            raise RuntimeError("no model")

    @staticmethod
    def clean_cache() -> None:
        return None


class Upgrades:
    lang = "en"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def sync_user_config(self) -> None:
        if self.fail:
            raise RuntimeError("sync failed")


@pytest.fixture
def served(entry, monkeypatch):
    Server.fail = False
    calls = []
    monkeypatch.setattr(entry, "WebSocketServer", Server)
    monkeypatch.setattr(entry, "upgrade_manager", Upgrades())
    monkeypatch.setattr(entry, "check_frontend_submodule", lambda lang: None)
    monkeypatch.setattr(entry.uvicorn, "run", lambda **kwargs: calls.append(kwargs))
    return calls


def test_version_and_log_files(entry, project_dir) -> None:
    entry.init_logger("WARNING")
    logger.debug("to file only")

    assert entry.get_version() == "9.9.9"
    # The upgrader writes its own log next to this one, in no fixed order.
    (debug_log,) = (project_dir / "logs").glob("debug_*.log")
    assert "to file only" in debug_log.read_text(encoding="utf-8")


def test_server_starts_with_the_user_config(entry, served, project_dir) -> None:
    entry.run("INFO")

    assert served[0]["host"] == "localhost"
    assert served[0]["port"] == 12393
    assert served[0]["log_level"] == "info"


def test_proxy_mode_and_config_sync_failure(
    entry, served, project_dir, monkeypatch
) -> None:
    path = project_dir / "conf.yaml"
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "enable_proxy: false", "enable_proxy: true"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(entry, "upgrade_manager", Upgrades(fail=True))

    entry.run("INFO")

    assert len(served) == 1


@pytest.mark.parametrize("problem", ["initialise", "locked", "config"])
def test_startup_failures_exit_with_an_error(
    entry, served, project_dir, monkeypatch, problem
) -> None:
    if problem == "initialise":
        Server.fail = True
    elif problem == "locked":

        class Busy:
            def __enter__(self):
                raise entry.SingleInstanceError("already running")

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(entry, "SingleInstanceLock", Busy)
    else:
        (project_dir / "conf.yaml").write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        entry.run("INFO")

    assert exit_info.value.code == 1
    assert served == []


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("outcome", ["present", "fetched", "still-missing", "error"])
def test_frontend_submodule_check(entry, monkeypatch, tmp_path, lang, outcome) -> None:
    root = tmp_path / "checkout"
    index = root / "frontend" / "index.html"
    index.parent.mkdir(parents=True)
    monkeypatch.setattr(entry, "__file__", str(root / "run_server.py"))
    commands = []

    def git(command, check):
        commands.append(command)
        if outcome == "error":
            raise subprocess.CalledProcessError(1, command)
        if outcome == "fetched":
            index.write_text("x", encoding="utf-8")

    monkeypatch.setattr(entry.subprocess, "run", git)
    monkeypatch.setattr(entry, "upgrade_manager", Upgrades())
    entry.upgrade_manager.lang = lang
    if outcome == "present":
        index.write_text("x", encoding="utf-8")

    entry.check_frontend_submodule(None if lang == "en" else lang)

    assert bool(commands) == (outcome != "present")


@pytest.mark.parametrize("flags", [[], ["--verbose", "--hf_mirror"]])
def test_script_entry_point(entry, project_dir, monkeypatch, flags) -> None:
    from src.open_llm_vtuber import server
    import uvicorn

    Server.fail = False
    calls = []
    monkeypatch.setattr(server, "WebSocketServer", Server)
    monkeypatch.setattr(uvicorn, "run", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["run_server.py", *flags])

    runpy.run_path(str(ROOT / "run_server.py"), run_name="__main__")

    assert calls[0]["log_level"] == ("debug" if flags else "info")
