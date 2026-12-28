"""Shared fixtures for isolating tests from the developer's runtime files."""

import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project_dir(tmp_path, monkeypatch) -> Path:
    """Create a throwaway project layout and make it the working directory.

    The server resolves its configuration, history, cache and static folders
    relative to the working directory, so tests must never run it in the repo.
    """
    for name in (
        "characters",
        "backgrounds",
        "avatars",
        "cache",
        "frontend/assets",
        "web_tool",
        "live2d-models/mao_pro/runtime",
    ):
        (tmp_path / name).mkdir(parents=True)
    shutil.copytree(ROOT / "config_templates", tmp_path / "config_templates")
    shutil.copy(ROOT / "model_dict.json", tmp_path / "model_dict.json")
    shutil.copy(ROOT / "config_templates" / "conf.default.yaml", tmp_path / "conf.yaml")

    model = tmp_path / "live2d-models" / "mao_pro"
    (model / "mao_pro.model3.json").write_text(json.dumps({}), encoding="utf-8")
    (model / "mao_pro.png").write_bytes(b"png")
    (tmp_path / "frontend" / "index.html").write_text(
        "<!doctype html><title>test</title>", encoding="utf-8"
    )
    (tmp_path / "web_tool" / "index.html").write_text(
        "<!doctype html><title>tool</title>", encoding="utf-8"
    )

    monkeypatch.chdir(tmp_path)
    return tmp_path
