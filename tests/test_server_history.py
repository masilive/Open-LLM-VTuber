"""Chat history persistence: durability, path safety and listing."""

import json
import os

import pytest

from src.open_llm_vtuber import chat_history_manager as history


@pytest.fixture(autouse=True)
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    history._summary_cache.clear()
    return tmp_path


def _file(uid: str, conf: str = "conf"):
    return os.path.join("chat_history", conf, f"{uid}.json")


def test_messages_are_stored_one_per_line_and_read_back() -> None:
    uid = history.create_new_history("conf")
    history.store_message("conf", uid, "human", "héllo\nthere", name="Me")
    history.store_message("conf", uid, "ai", "hi", avatar="a.png")

    with open(_file(uid), encoding="utf-8") as f:
        text = f.read()
    assert len(text.strip().splitlines()) == 5  # brackets, metadata, two messages
    assert [m["content"] for m in history.get_history("conf", uid)] == [
        "héllo\nthere",
        "hi",
    ]
    assert history.get_history("conf", uid)[0]["name"] == "Me"
    assert history.get_history("conf", uid)[1]["avatar"] == "a.png"
    assert not [n for n in os.listdir("chat_history/conf") if n.endswith(".tmp")]


def test_legacy_indented_files_are_still_readable() -> None:
    os.makedirs("chat_history/conf")
    with open(_file("old"), "w", encoding="utf-8") as f:
        json.dump([{"role": "human", "timestamp": "t", "content": "x"}], f, indent=2)
    history.store_message("conf", "old", "ai", "y")
    assert [m["content"] for m in history.get_history("conf", "old")] == ["x", "y"]


@pytest.mark.parametrize("damage", ['[{"role": "huma', '{"not": "a list"}'])
def test_damaged_history_is_preserved_not_overwritten(damage: str) -> None:
    os.makedirs("chat_history/conf")
    with open(_file("broken"), "w", encoding="utf-8") as f:
        f.write(damage)

    history.store_message("conf", "broken", "human", "new")

    backups = [n for n in os.listdir("chat_history/conf") if n.endswith(".corrupt")]
    assert len(backups) == 1
    with open(os.path.join("chat_history/conf", backups[0]), encoding="utf-8") as f:
        assert f.read() == damage
    assert [m["content"] for m in history.get_history("conf", "broken")] == ["new"]


def test_failed_write_keeps_the_previous_file(monkeypatch) -> None:
    uid = history.create_new_history("conf")
    history.store_message("conf", uid, "human", "kept")

    def explode(*_args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(history.os, "replace", explode)
        with pytest.raises(OSError):
            history.store_message("conf", uid, "ai", "lost")

    assert [m["content"] for m in history.get_history("conf", uid)] == ["kept"]
    assert [n for n in os.listdir("chat_history/conf") if n.endswith(".tmp")] == []


@pytest.mark.parametrize(
    "unsafe", ["..", ".", "", "ab:cd", "x*", "a\x00b", "n" * 256, 'q"', None, 7]
)
def test_unsafe_identifiers_are_rejected(unsafe) -> None:
    with pytest.raises(ValueError):
        history._sanitize_path_component(unsafe)
    assert history.history_exists("conf", unsafe) is False


def test_directory_components_are_stripped_from_identifiers() -> None:
    assert history._sanitize_path_component(" ../../etc/passwd ") == "passwd"
    with pytest.raises(ValueError):
        history.create_new_history("..")
    assert not os.path.exists("conf.json")


def test_history_exists_only_for_real_files() -> None:
    uid = history.create_new_history("conf")
    assert history.history_exists("conf", uid) is True
    assert history.history_exists("conf", "missing") is False


def test_missing_arguments_are_harmless() -> None:
    assert history.create_new_history("") == ""
    history.store_message("", "u", "human", "x")
    history.store_message("c", "", "human", "x")
    assert history.get_history("", "u") == []
    assert history.get_history("c", "") == []
    assert history.get_history("c", "absent") == []
    assert history.get_metadata("", "u") == {}
    assert history.get_metadata("c", "absent") == {}
    assert history.update_metadate("", "u", {}) is False
    assert history.update_metadate("c", "absent", {}) is False
    assert history.delete_history("", "") is False
    assert history.delete_history("c", "absent") is False
    assert history.get_history_list("") == []
    assert history.modify_latest_message("", "", "ai", "x") is False
    assert history.modify_latest_message("c", "absent", "ai", "x") is False
    assert history.rename_history_file("", "a", "b") is False
    assert history.rename_history_file("c", "absent", "b") is False
    with pytest.raises(ValueError):
        history._ensure_conf_dir("")
    assert not os.path.exists("chat_history")


def test_creation_failure_returns_empty_uid(monkeypatch) -> None:
    def explode(*_args):
        raise OSError("read only")

    monkeypatch.setattr(history, "_write_history_file", explode)
    assert history.create_new_history("conf") == ""


def test_metadata_is_merged_or_created() -> None:
    uid = history.create_new_history("conf")
    assert history.get_metadata("conf", uid)["role"] == "metadata"
    assert history.update_metadate("conf", uid, {"resume_id": "r1"}) is True
    assert history.get_metadata("conf", uid)["resume_id"] == "r1"

    with open(_file("plain"), "w", encoding="utf-8") as f:
        json.dump([{"role": "human", "timestamp": "t", "content": "x"}], f)
    assert history.get_metadata("conf", "plain") == {}
    assert history.update_metadate("conf", "plain", {"a": 1}) is True
    assert history.get_metadata("conf", "plain")["a"] == 1

    with open(_file("bad"), "w", encoding="utf-8") as f:
        f.write("nonsense")
    assert history.get_metadata("conf", "bad") == {}
    assert history.update_metadate("conf", "bad", {}) is False
    assert history.get_history("conf", "bad") == []


def test_listing_sorts_newest_first_and_removes_empty_histories() -> None:
    older = history.create_new_history("conf")
    history.store_message("conf", older, "human", "one")
    newer = history.create_new_history("conf")
    history.store_message("conf", newer, "human", "two")
    empty = history.create_new_history("conf")
    with open(_file(older), encoding="utf-8") as f:
        data = json.load(f)
    data[-1]["timestamp"] = "2000-01-01T00:00:00"
    history._write_history_file(_file(older), data)
    with open(_file("bad"), "w", encoding="utf-8") as f:
        f.write("nonsense")
    with open("chat_history/conf/notes.txt", "w", encoding="utf-8") as f:
        f.write("ignored")

    listed = history.get_history_list("conf")

    assert [item["uid"] for item in listed] == [newer, older]
    assert not history.history_exists("conf", empty)


def test_listing_parses_only_changed_files(monkeypatch) -> None:
    uid = history.create_new_history("conf")
    history.store_message("conf", uid, "human", "one")
    history.get_history_list("conf")
    reads = []
    original = history._read_history_file
    monkeypatch.setattr(
        history, "_read_history_file", lambda p: reads.append(p) or original(p)
    )

    assert history.get_history_list("conf")[0]["latest_message"]["content"] == "one"
    assert reads == []

    history.store_message("conf", uid, "ai", "two")
    reads.clear()
    assert history.get_history_list("conf")[0]["latest_message"]["content"] == "two"
    assert len(reads) == 1


def test_sole_empty_history_is_kept_and_errors_are_contained(monkeypatch) -> None:
    only = history.create_new_history("conf")
    assert history.get_history_list("conf") == []
    assert history.history_exists("conf", only)

    second = history.create_new_history("conf")

    def refuse(_path):
        raise OSError("locked")

    monkeypatch.setattr(history.os, "remove", refuse)
    assert history.get_history_list("conf") == []
    assert history.history_exists("conf", second)
    assert history.delete_history("conf", second) is False

    monkeypatch.setattr(history.os, "listdir", refuse)
    assert history.get_history_list("conf") == []


def test_latest_message_is_modified_only_for_matching_role() -> None:
    uid = history.create_new_history("conf")
    history.store_message("conf", uid, "ai", "full reply")
    assert history.modify_latest_message("conf", uid, "human", "x") is False
    assert history.modify_latest_message("conf", uid, "ai", "cut") is True
    assert history.get_history("conf", uid)[-1]["content"] == "cut"

    history._write_history_file(_file("none"), [])
    assert history.modify_latest_message("conf", "none", "ai", "x") is False
    with open(_file("bad"), "w", encoding="utf-8") as f:
        f.write("nonsense")
    assert history.modify_latest_message("conf", "bad", "ai", "x") is False


def test_rename_moves_the_file_and_reports_failures(monkeypatch) -> None:
    uid = history.create_new_history("conf")
    assert history.rename_history_file("conf", uid, "renamed") is True
    assert history.history_exists("conf", "renamed")

    def refuse(*_args):
        raise OSError("busy")

    monkeypatch.setattr(history.os, "rename", refuse)
    assert history.rename_history_file("conf", "renamed", "again") is False


def test_traversal_check_rejects_escaping_paths(monkeypatch) -> None:
    monkeypatch.setattr(history, "_sanitize_path_component", lambda value: value)
    with pytest.raises(ValueError, match="traversal"):
        history._get_safe_history_path("conf", "../../escape")


def test_delete_removes_the_file_and_store_recreates_it() -> None:
    uid = history.create_new_history("conf")
    assert history.delete_history("conf", uid) is True
    assert not history.history_exists("conf", uid)

    history.store_message("conf", uid, "human", "again")
    assert [m["content"] for m in history.get_history("conf", uid)] == ["again"]
