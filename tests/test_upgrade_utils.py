"""Tests for the upgrade tools' helpers: language, commands and YAML comparison."""

import ctypes
import locale
import platform
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger

from upgrade_codes import compare_yaml
from upgrade_codes.upgrade_core import language
from upgrade_codes.upgrade_core.upgrade_utils import UpgradeUtility
from upgrade_codes.upgrade_manager import UpgradeManager

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def messages() -> list:
    captured = []
    sink = logger.add(captured.append, level="DEBUG", format="{message}")
    yield captured
    try:
        logger.remove(sink)
    except ValueError:
        pass  # UpgradeManager removes every sink.


def fake_system(monkeypatch, name: str, encoding: str = "UTF-8") -> None:
    monkeypatch.setattr(platform, "system", lambda: name)
    monkeypatch.setattr(locale, "getpreferredencoding", lambda: encoding)


@pytest.mark.parametrize(
    ("ui_language", "expected"), [(0x0804, "zh"), (0x0409, "en"), (0, "en")]
)
def test_windows_language(monkeypatch, ui_language, expected) -> None:
    fake_system(monkeypatch, "Windows")
    kernel32 = SimpleNamespace(GetUserDefaultUILanguage=lambda: ui_language)
    monkeypatch.setattr(
        ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False
    )

    assert language.get_system_language() == expected


def test_windows_language_api_failure(monkeypatch) -> None:
    fake_system(monkeypatch, "Windows", "cp936")
    monkeypatch.setattr(ctypes, "windll", None, raising=False)

    assert language.get_system_language() == "zh"


@pytest.mark.parametrize(("apple", "expected"), [("zh_CN", "zh"), ("en_GB", "en")])
def test_macos_language(monkeypatch, apple, expected) -> None:
    fake_system(monkeypatch, "Darwin")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=apple + "\n")
    )

    assert language.get_system_language() == expected


def test_macos_without_defaults_command(monkeypatch) -> None:
    fake_system(monkeypatch, "Darwin")

    def missing(*args, **kwargs):
        raise FileNotFoundError("defaults")

    monkeypatch.setattr(subprocess, "run", missing)

    assert language.get_system_language() == "en"


@pytest.mark.parametrize(
    ("lang", "expected"), [("zh_TW.UTF-8", "zh"), ("de_DE", "en"), (None, "en")]
)
def test_linux_language(monkeypatch, lang, expected) -> None:
    fake_system(monkeypatch, "Linux")
    if lang is None:
        monkeypatch.delenv("LANG", raising=False)
    else:
        monkeypatch.setenv("LANG", lang)

    assert language.get_system_language() == expected


def test_other_system_uses_the_encoding(monkeypatch) -> None:
    fake_system(monkeypatch, "FreeBSD", "big5")

    assert language.get_system_language() == "zh"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [(["x", "ZH"], "zh"), (["x", "--verbose"], "system"), (["x"], "system")],
)
def test_language_argument(monkeypatch, argv, expected) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(language, "get_system_language", lambda: "system")

    assert language.select_language() == expected


def test_run_command_results(tmp_path) -> None:
    utility = UpgradeUtility(logger, "en")

    ok, output = utility.run_command([sys.executable, "-c", "print('hi')"])
    assert (ok, output.strip()) == (True, "hi")

    ok, output = utility.run_command(
        [sys.executable, "-c", "print('out'); raise SystemExit('err')"]
    )
    assert ok is False
    assert "out" in output and "err" in output and "code 1" in output

    ok, output = utility.run_command([str(tmp_path / "missing-program")])
    assert ok is False and output.startswith("Unexpected error")


def test_git_detection(monkeypatch) -> None:
    utility = UpgradeUtility(logger, "en")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert utility.check_git_installed() is False
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/git")
    assert utility.check_git_installed() is True


@pytest.mark.parametrize("succeeds", [True, False])
def test_system_information(messages, succeeds) -> None:
    utility = UpgradeUtility(logger, "en")
    utility.run_command = lambda command: (succeeds, "value\n")

    utility.log_system_info()

    log = "".join(messages)
    assert "Python " in log
    assert ("Git version: value" in log) is succeeds
    assert ("Current branch: value" in log) is succeeds


def test_submodule_list(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    utility = UpgradeUtility(logger, "en")
    assert utility.get_submodule_list() == []

    (tmp_path / ".gitmodules").write_text(
        '[submodule "a b"]\n\tpath = some dir\n\turl = x\n', encoding="utf-8"
    )
    assert utility.get_submodule_list() == ["some dir"]

    (tmp_path / ".gitmodules").write_text("[submodule\n", encoding="utf-8")
    assert utility.get_submodule_list() == []


def test_manager_requires_a_config_and_writes_a_log(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["upgrade.py", "en"])
    manager = UpgradeManager()
    try:
        with pytest.raises(SystemExit) as error:
            manager.check_user_config_exists()
        assert error.value.code == 1
        assert "conf.yaml not found" in capsys.readouterr().out

        (tmp_path / "conf.yaml").write_text("a: 1\n", encoding="utf-8")
        manager.check_user_config_exists()
        manager.logger.info("logged line")
    finally:
        logger.remove()
        logger.add(sys.stderr)

    log_file = next((tmp_path / "logs").glob("upgrade_*.log"))
    assert "logged line" in log_file.read_text(encoding="utf-8")


def write(path: Path, content: str) -> str:
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_compare_identical_files(tmp_path, capsys) -> None:
    first = write(tmp_path / "a.yaml", "a:\n  b: 1\n")

    assert compare_yaml.main(first, first) == []
    assert "key 完全一致" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("first", "second", "only", "differences"),
    [
        ("a: 1\nx: 1\n", "a: 2\n", "x", ["a"]),
        ("a: 1\n", "a: 1\ny: 1\n", "y", []),
    ],
)
def test_compare_different_files(
    tmp_path, capsys, first, second, only, differences
) -> None:
    result = compare_yaml.main(
        write(tmp_path / "a.yaml", first), write(tmp_path / "b.yaml", second)
    )

    assert [item["key_path"] for item in result] == differences
    assert f"  - {only}" in capsys.readouterr().out


def test_missing_path_has_no_value() -> None:
    assert compare_yaml.get_value_by_path({"a": 1}, "a.b") is None


def test_compare_script(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config_templates").mkdir()
    write(tmp_path / "conf.yaml", "a: 1\n")
    write(tmp_path / "config_templates" / "conf.ZH.default.yaml", "a: 1\n")

    runpy.run_path(str(ROOT / "upgrade_codes" / "compare_yaml.py"), run_name="__main__")

    assert "key 完全一致" in capsys.readouterr().out
