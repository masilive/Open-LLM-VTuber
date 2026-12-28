"""Tests for backing up, merging and version-upgrading the user's conf.yaml."""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import pytest
from loguru import logger
from ruamel.yaml import YAML

from upgrade_codes.config_sync import ConfigSynchronizer, merge_missing
from upgrade_codes.from_version.v_1_1_1 import MAO_PRO_URL, to_v_1_2_1
from upgrade_codes.upgrade_core import file_utils
from upgrade_codes.upgrade_core.comment_sync import CommentSynchronizer
from upgrade_codes.upgrade_core.constants import (
    TEXTS,
    TEXTS_COMPARE,
    UPGRADE_TEXTS,
    get_current_script_version,
)
from upgrade_codes.upgrade_core.file_utils import (
    ConfigError,
    backup_file,
    load_mapping,
    plain_load,
    read_text,
    write_bytes_atomic,
    write_text_atomic,
    write_yaml_checked,
)
from upgrade_codes.version_manager import VersionUpgradeManager

ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-do-not-log-me"

SMALL_DEFAULT = """\
# default header
system_config:
  # version comment
  conf_version: 'v1.2.1'
  port: 12393 # port comment
  new_option: 'yes' # new option comment
  items: # items comment
    - a
character_config:
  # name comment
  conf_name: 'Mao'
"""


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    shutil.copytree(ROOT / "config_templates", tmp_path / "config_templates")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def messages() -> list:
    captured = []
    sink = logger.add(captured.append, level="DEBUG", format="{level} {message}")
    yield captured
    logger.remove(sink)


def text_of(path) -> str:
    return Path(path).read_text(encoding="utf-8")


def small_project(project: Path, user: str, default: str = SMALL_DEFAULT) -> None:
    (project / "config_templates" / "conf.default.yaml").write_text(
        default, encoding="utf-8"
    )
    (project / "conf.yaml").write_text(user, encoding="utf-8")


def history(name: str = "conf.yaml") -> list[Path]:
    return sorted(Path("config_backups").glob(f"{name}.*.bak"))


def test_missing_config_is_copied_from_the_template(project, messages) -> None:
    ConfigSynchronizer("en", logger).sync_user_config()

    template = project / "config_templates" / "conf.default.yaml"
    assert (project / "conf.yaml").read_bytes() == template.read_bytes()
    assert not (project / "conf.yaml.backup").exists()
    assert any(TEXTS["en"]["no_config"] in m for m in messages)


def test_chinese_users_get_the_chinese_template(project) -> None:
    ConfigSynchronizer("zh", logger).sync_user_config()

    template = project / "config_templates" / "conf.ZH.default.yaml"
    assert (project / "conf.yaml").read_bytes() == template.read_bytes()


def test_backups_are_kept_only_for_changed_content(project) -> None:
    (project / "conf.yaml").write_text("a: 1\n", encoding="utf-8")
    sync = ConfigSynchronizer("en", logger)

    sync.sync_user_config()
    sync.sync_user_config()
    assert len(history()) == 1

    (project / "conf.yaml").write_text("a: 2\n", encoding="utf-8")
    sync.sync_user_config()

    assert [text_of(path) for path in history()] == ["a: 1\n", "a: 2\n"]
    assert text_of("conf.yaml.backup") == "a: 2\n"
    assert text_of("config_backups/.gitignore") == "*\n"


def test_backup_from_an_earlier_tool_version_is_preserved(project) -> None:
    (project / "conf.yaml.backup").write_text("original: true\n", encoding="utf-8")
    (project / "conf.yaml").write_text("stripped: true\n", encoding="utf-8")

    backup_file("conf.yaml", latest="conf.yaml.backup")

    assert [text_of(path) for path in history()] == [
        "original: true\n",
        "stripped: true\n",
    ]


def test_backups_made_within_one_clock_tick_do_not_overwrite(
    project, monkeypatch
) -> None:
    class FrozenClock:
        @staticmethod
        def now():
            return datetime(2026, 1, 1)

    monkeypatch.setattr(file_utils, "datetime", FrozenClock)
    for value in ("1", "2", "3"):
        (project / "conf.yaml").write_text(value, encoding="utf-8")
        assert backup_file("conf.yaml") is not None

    assert [text_of(path) for path in history()] == ["1", "2", "3"]


def test_update_never_removes_or_replaces_user_settings(project, messages) -> None:
    yaml = YAML()
    yaml.preserve_quotes = True
    with open("config_templates/conf.default.yaml", encoding="utf-8") as file:
        data = yaml.load(file)
    llm_configs = data["character_config"]["agent_config"]["llm_configs"]
    llm_configs["my_llm"] = {"llm_api_key": SECRET, "model": "mine"}
    data["system_config"]["port"] = 9999
    data["system_config"].yaml_add_eol_comment("my own port comment", "port")
    del data["system_config"]["config_alts_dir"]
    with open("conf.yaml", "w", encoding="utf-8") as file:
        yaml.dump(data, file)
    original = text_of("conf.yaml")
    sync = ConfigSynchronizer("en", logger)

    assert sync.update_user_config() is True
    sync.sync_user_config()  # a later server start

    updated = plain_load(text_of("conf.yaml"))
    assert updated["system_config"]["port"] == 9999
    assert updated["system_config"]["config_alts_dir"] == "characters"
    mine = updated["character_config"]["agent_config"]["llm_configs"]["my_llm"]
    assert mine == {"llm_api_key": SECRET, "model": "mine"}
    assert "my own port comment" in text_of("conf.yaml")
    assert text_of(history()[0]) == original
    log = "".join(messages)
    assert "llm_configs.my_llm" in log
    assert SECRET not in log


def test_up_to_date_config_is_not_rewritten(project, messages) -> None:
    shutil.copy("config_templates/conf.default.yaml", "conf.yaml")
    before = (project / "conf.yaml").read_bytes()

    assert ConfigSynchronizer("en", logger).update_user_config() is True

    assert (project / "conf.yaml").read_bytes() == before
    assert any(TEXTS["en"]["merged_config_none"] in m for m in messages)


def test_new_keys_arrive_with_comments_and_old_comments_survive(project) -> None:
    user = (
        "system_config:\n"
        "  # my note about the version\n"
        "  conf_version: 'v1.2.1'\n"
        "  port: 1 # mine\n"
        "  items: a\n"
        "  extra: true\n"
    )
    small_project(project, user)

    assert ConfigSynchronizer("en", logger).update_user_config() is True

    result = text_of("conf.yaml")
    assert "# my note about the version" in result
    assert "port: 1 # mine" in result
    assert "new option comment" in result
    assert "name comment" in result
    assert "version comment" not in result
    # A scalar where the template has a list keeps its value and gets no comment.
    assert "items comment" not in result
    assert plain_load(result)["system_config"] == {
        "conf_version": "v1.2.1",
        "port": 1,
        "items": "a",
        "extra": True,
        "new_option": "yes",
    }


def test_comment_sync_fills_only_keys_without_comments(project, messages) -> None:
    user = (
        "system_config:\n"
        "  conf_version: 'v1.2.1'\n"
        "  port: 1\n"
        "  new_option: 'no' # keep this\n"
        "  items:\n"
        "    - b\n"
        "character_config:\n"
        "  conf_name: 'x'\n"
    )
    small_project(project, user)
    sync = ConfigSynchronizer("en", logger)

    assert sync.sync_comments() > 0

    result = text_of("conf.yaml")
    assert "port comment" in result and "items comment" in result
    assert "new option comment" not in result and "keep this" in result
    assert plain_load(result) == plain_load(user)
    assert sync.sync_comments() == 0
    assert any(TEXTS_COMPARE["en"]["comments_up_to_date"] in m for m in messages)


def test_comment_sync_failure_leaves_the_file_alone(project, messages) -> None:
    small_project(project, "a: 1\n", default="a: [\n")
    synchronizer = CommentSynchronizer(
        "config_templates/conf.default.yaml", "conf.yaml", logger, TEXTS_COMPARE["en"]
    )

    assert synchronizer.sync() == 0

    assert text_of("conf.yaml") == "a: 1\n"
    assert any("Failed to synchronize comments" in m for m in messages)


def test_list_comments_are_added_only_to_lists(project) -> None:
    default = (
        "a:\n  items: # about items\n    - x\n  other: 1 # about other\n"
        "  absent: 1 # about absent\n"
    )
    small_project(project, "a:\n  items:\n    - y\n  other:\n    - 2\n", default)

    assert ConfigSynchronizer("en", logger).sync_comments() == 1

    result = text_of("conf.yaml")
    assert "about items" in result and "about other" not in result
    assert "absent" not in result


def test_parse_errors_without_a_position_still_name_the_file() -> None:
    with pytest.raises(ConfigError, match="^bad bytes is not valid YAML$"):
        plain_load("a: \x00", "bad bytes")


def test_new_file_takes_permissions_from_nowhere(tmp_path) -> None:
    write_bytes_atomic(tmp_path / "new", b"data", mode_from=tmp_path / "missing")

    assert (tmp_path / "new").read_bytes() == b"data"


def test_merge_keeps_existing_values_of_any_type() -> None:
    user = {"a": None, "b": {"kept": 0}, "c": 5}
    default = {"a": {"x": 1}, "b": {"kept": 1, "added": 2}, "c": {"y": 1}, "d": [1]}

    added = merge_missing(user, default)

    assert added == ["b.added", "d"]
    assert user == {"a": None, "b": {"kept": 0, "added": 2}, "c": 5, "d": [1]}
    assert user["d"] is not default["d"]


@pytest.mark.parametrize(
    "content",
    [f"llm_api_key: {SECRET}\nbroken: [1,\n", "", "- a list\n", f"k: {SECRET}\nk: 2\n"],
    ids=["syntax", "empty", "list", "duplicate-key"],
)
def test_unreadable_config_is_left_untouched(project, messages, content) -> None:
    (project / "conf.yaml").write_text(content, encoding="utf-8")

    assert ConfigSynchronizer("en", logger).update_user_config() is False

    assert text_of("conf.yaml") == content
    assert any("Config update failed" in m for m in messages)
    assert SECRET not in "".join(messages)


def test_missing_config_makes_the_update_fail(project) -> None:
    assert ConfigSynchronizer("en", logger).update_user_config() is False


def test_failed_write_keeps_the_previous_file(project, monkeypatch) -> None:
    small_project(project, "system_config:\n  conf_version: 'v1.2.1'\n")
    before = (project / "conf.yaml").read_bytes()
    real_replace = os.replace

    def fail_for_config(source, target):
        if Path(target).name == "conf.yaml":
            raise OSError("disk full")
        real_replace(source, target)

    monkeypatch.setattr(file_utils.os, "replace", fail_for_config)

    assert ConfigSynchronizer("en", logger).update_user_config() is False

    assert (project / "conf.yaml").read_bytes() == before
    assert not list(project.glob(".conf.yaml.*"))


def test_rewrite_that_would_change_values_is_refused(project) -> None:
    (project / "conf.yaml").write_text("a: 1\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Refusing"):
        write_yaml_checked("conf.yaml", "a: 2\n", {"a": 1})

    assert text_of("conf.yaml") == "a: 1\n"


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_line_endings_are_preserved(tmp_path, newline) -> None:
    path = tmp_path / "file.txt"
    path.write_bytes(b"old" + newline)

    write_text_atomic(path, "one\ntwo\n")

    assert path.read_bytes() == b"one" + newline + b"two" + newline


def test_writing_through_a_symlink_keeps_the_link(tmp_path) -> None:
    real = tmp_path / "real.yaml"
    real.write_bytes(b"old")
    link = tmp_path / "conf.yaml"
    try:
        link.symlink_to(real)
    except OSError:
        pytest.skip("creating symlinks needs extra rights on this system")

    write_bytes_atomic(link, b"new")

    assert link.is_symlink()
    assert real.read_bytes() == b"new"


def test_config_encodings(tmp_path, monkeypatch) -> None:
    path = tmp_path / "conf.yaml"
    path.write_bytes("\ufeffname: 米粒\n".encode("utf-8"))
    assert load_mapping(path)[0]["name"] == "米粒"

    path.write_bytes("name: 米粒\n".encode("gbk"))
    assert load_mapping(path)[0]["name"] == "米粒"

    monkeypatch.setattr(
        file_utils, "load_text_file_with_guess_encoding", lambda _: None
    )
    with pytest.raises(ConfigError, match="Cannot decode"):
        read_text(path)


def test_current_script_version(project) -> None:
    assert get_current_script_version() == "UNKNOWN"
    (project / "conf.yaml").write_text("system_config:\n", encoding="utf-8")
    assert get_current_script_version() == "UNKNOWN"
    (project / "conf.yaml").write_text(
        "system_config:\n  conf_version: v9\n", encoding="utf-8"
    )
    assert get_current_script_version() == "v9"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("system_config:\n", "v1.1.1"),
        ("system_config:\n  conf_version: 'soon'\n", "v1.1.1"),
        ("system_config:\n  conf_version: 'v0.9.0'\n", "v1.1.1"),
        ("system_config:\n  conf_version: 'v1.2.0'\n", "v1.2.0"),
        ("other: 1\n", "v1.1.1"),
    ],
)
def test_old_version_is_read_from_the_user_config(project, content, expected) -> None:
    (project / "conf.yaml").write_text(content, encoding="utf-8")

    assert ConfigSynchronizer("en", logger).get_old_version() == expected


def test_newer_config_than_the_template_is_not_migrated(project, messages) -> None:
    small_project(project, "system_config:\n  conf_version: 'v9.0.0'\n")

    assert ConfigSynchronizer("en", logger).update_user_config() is True

    assert plain_load(text_of("conf.yaml"))["system_config"]["conf_version"] == "v9.0.0"
    assert any("No upgrade routine for version v9.0.0" in m for m in messages)


OLD_CONFIG = """\
# my header
system_config:
  conf_version: 'v1.2.0' # version
  port: 12393
character_config:
  conf_name: 'shizuku-local'
  conf_uid: 'shizuku-local-001'
  character_name: 'Shizuku'
  avatar: shizuku.png
  live2d_model_name: "shizuku-local"
  persona_prompt: |
    Keep this text.
  vad_config:
    vad_model: 'silero_vad'
  asr_config:
    faster_whisper:
      model_path: 'distil-medium.en'
      language: 'en'
"""

OLD_MODELS = [
    {"name": "shizuku-local", "url": "/gone/a.model3.json"},
    {"name": "shizuku", "url": "/live2d-models/shizuku/kept.model3.json"},
    {"name": "mashiro"},
    {"name": "mao_pro", "url": "/live2d-models/mao_pro/old.json", "kScale": 0.2},
    {"name": "custom", "kScale": 0.7},
]


def old_project(project: Path, config: str = OLD_CONFIG) -> None:
    (project / "conf.yaml").write_text(config, encoding="utf-8")
    (project / "model_dict.json").write_text(json.dumps(OLD_MODELS), encoding="utf-8")
    kept = project / "live2d-models" / "shizuku" / "kept.model3.json"
    kept.parent.mkdir(parents=True)
    kept.write_text("{}", encoding="utf-8")


@pytest.mark.parametrize(("lang", "asr_language"), [("en", "en"), ("zh", "zh")])
def test_old_config_is_migrated_without_losing_comments(
    project, lang, asr_language
) -> None:
    old_project(project)

    version = VersionUpgradeManager(lang, logger).upgrade("v1.2.0")

    assert version == "v1.2.1"
    text = text_of("conf.yaml")
    for kept in ("# my header", "# version", "conf_version: 'v1.2.1'", "Keep this"):
        assert kept in text
    assert "!!" not in text
    data = plain_load(text)
    assert data["system_config"] == {"conf_version": "v1.2.1", "port": 12393}
    character = data["character_config"]
    assert character["conf_name"] == "mao_pro"
    assert character["conf_uid"] == "mao_pro_001"
    assert character["character_name"] == "Mao"
    assert character["avatar"] == "mao.png"
    assert character["live2d_model_name"] == "mao_pro"
    assert character["vad_config"]["vad_model"] is None
    assert character["asr_config"]["faster_whisper"] == {
        "model_path": "large-v3-turbo",
        "language": asr_language,
    }


def test_model_list_migration_keeps_installed_and_custom_models(project) -> None:
    old_project(project)

    VersionUpgradeManager("en", logger).upgrade("v1.1.1")

    models = json.loads(text_of("model_dict.json"))
    assert [model["name"] for model in models] == ["shizuku", "mao_pro", "custom"]
    assert models[1] == {"name": "mao_pro", "url": MAO_PRO_URL, "kScale": 0.5}
    assert json.loads(text_of(history("model_dict.json")[0])) == OLD_MODELS


def test_current_mao_entry_keeps_the_user_scale(project) -> None:
    models = [{"name": "mao_pro", "url": MAO_PRO_URL, "kScale": 0.9}]

    assert to_v_1_2_1("conf.yaml", "en").upgrade_models(models) == models


@pytest.mark.parametrize(
    "config",
    [
        "system_config:\ncharacter_config:\n",
        "system_config: {}\ncharacter_config:\n  vad_config:\n  asr_config:\n",
        "character_config:\n  avatar:\n    - a\n  asr_config:\n    faster_whisper:\n",
    ],
)
def test_migration_tolerates_empty_sections(project, config) -> None:
    (project / "conf.yaml").write_text(config, encoding="utf-8")

    assert VersionUpgradeManager("en", logger).upgrade("v1.1.1") == "v1.2.1"

    assert plain_load(text_of("conf.yaml")) is not None


@pytest.mark.parametrize("model_dict", [None, '{"models": []}', "[]"])
def test_model_list_is_only_rewritten_when_it_changes(project, model_dict) -> None:
    (project / "conf.yaml").write_text(OLD_CONFIG, encoding="utf-8")
    if model_dict is not None:
        (project / "model_dict.json").write_text(model_dict, encoding="utf-8")

    assert VersionUpgradeManager("en", logger).upgrade("v1.2.0") == "v1.2.1"

    assert not history("model_dict.json")
    if model_dict is not None:
        assert text_of("model_dict.json") == model_dict


def test_bad_model_list_aborts_before_anything_is_written(project, messages) -> None:
    old_project(project)
    (project / "model_dict.json").write_text("[", encoding="utf-8")

    assert ConfigSynchronizer("en", logger).update_user_config() is False

    assert text_of("conf.yaml") == OLD_CONFIG
    assert text_of("model_dict.json") == "["
    assert any("model_dict.json" in m for m in messages)


def test_full_update_upgrades_an_old_config(project, messages) -> None:
    old_project(project)

    assert ConfigSynchronizer("en", logger).update_user_config() is True

    data = plain_load(text_of("conf.yaml"))
    assert data["system_config"]["conf_version"] == "v1.2.1"
    assert data["system_config"]["host"] == "localhost"
    assert any("v1.2.0 → v1.2.1" in m for m in messages)


@pytest.mark.parametrize("table", [TEXTS, TEXTS_COMPARE, UPGRADE_TEXTS])
def test_both_languages_have_the_same_messages(table) -> None:
    assert table["en"].keys() == table["zh"].keys()
