"""Loading persona and utility prompt files."""

import os

import pytest

from prompts import prompt_loader


def test_every_shipped_utility_prompt_loads() -> None:
    names = [
        name[:-4]
        for name in os.listdir(prompt_loader.UTIL_PROMPT_DIR)
        if name.endswith(".txt")
    ]

    assert names
    assert all(prompt_loader.load_util(name).strip() for name in names)


def test_personas_in_other_encodings(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(prompt_loader, "PERSONA_PROMPT_DIR", str(tmp_path))
    (tmp_path / "gbk.txt").write_bytes("你好".encode("gbk"))
    (tmp_path / "wide.txt").write_bytes("hello".encode("utf-16"))

    assert prompt_loader.load_persona("gbk") == "你好"
    assert prompt_loader.load_persona("wide") == "hello"


def test_missing_prompts_are_reported() -> None:
    with pytest.raises(FileNotFoundError):
        prompt_loader.load_util("no_such_prompt")
    with pytest.raises(FileNotFoundError):
        prompt_loader.load_persona("no_such_persona")


@pytest.mark.parametrize("detected", [None, "ascii", "raise"])
def test_undecodable_prompts_are_an_error(tmp_path, monkeypatch, detected) -> None:
    def detect(_):
        if detected == "raise":
            raise RuntimeError("detector")
        return {"encoding": detected}

    monkeypatch.setattr(prompt_loader, "UTIL_PROMPT_DIR", str(tmp_path))
    monkeypatch.setattr(prompt_loader.chardet, "detect", detect)
    (tmp_path / "broken.txt").write_bytes(b"\xff\xfe\x00")

    with pytest.raises(UnicodeError, match="any encoding"):
        prompt_loader.load_util("broken")
