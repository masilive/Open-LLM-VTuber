"""Tests for upgrade.py against real scratch git repositories."""

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from loguru import logger

import upgrade
from upgrade_codes.upgrade_core.constants import TEXTS
from upgrade_codes.upgrade_manager import UpgradeManager

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "system_config:\n  conf_version: 'v1.2.1'\n  my_key: keep\n"
EN = TEXTS["en"]


def git(*args: str, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout


def commit(repo: Path, name: str, content: str, push: bool = True) -> None:
    (repo / name).write_text(content, encoding="utf-8")
    git("add", name, cwd=repo)
    git("commit", "-m", f"change {name}", cwd=repo)
    if push:
        git("push", cwd=repo)


@pytest.fixture
def git_env(tmp_path, monkeypatch) -> None:
    """Isolate git from the developer's configuration."""
    config = tmp_path / "gitconfig"
    config.write_text(
        "[user]\n\tname = Test\n\temail = test@example.invalid\n"
        "[init]\n\tdefaultBranch = main\n"
        "[protocol.file]\n\tallow = always\n"
        "[core]\n\tautocrlf = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def make_origin(root: Path, name: str) -> tuple[Path, Path]:
    """Create a bare repository and a clone used to publish to it."""
    bare = root / f"{name}.git"
    author = root / f"{name}-author"
    git("init", "--bare", "-b", "main", str(bare), cwd=root)
    git("clone", str(bare), str(author), cwd=root)
    git("symbolic-ref", "HEAD", "refs/heads/main", cwd=author)
    return bare, author


@pytest.fixture
def repos(tmp_path, git_env, monkeypatch):
    """An origin, an author clone, and the user's checkout as working directory."""
    bare, author = make_origin(tmp_path, "origin")
    shutil.copytree(ROOT / "config_templates", author / "config_templates")
    (author / ".gitignore").write_text(
        "conf.yaml\nconf.yaml.backup\nlogs/\n", encoding="utf-8"
    )
    (author / "tracked.txt").write_text("original\n", encoding="utf-8")
    (author / "other.txt").write_text("one\n", encoding="utf-8")
    git("add", "-A", cwd=author)
    git("commit", "-m", "init", cwd=author)
    git("push", "-u", "origin", "main", cwd=author)

    user = tmp_path / "user"
    git("clone", str(bare), str(user), cwd=tmp_path)
    (user / "conf.yaml").write_text(CONFIG, encoding="utf-8")
    monkeypatch.chdir(user)
    monkeypatch.setattr(sys, "argv", ["upgrade.py", "en"])
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    yield author, user
    logger.remove()
    logger.add(sys.stderr)


@pytest.fixture
def run():
    """Run the upgrade and collect what it logs."""

    def _run(manager: UpgradeManager | None = None):
        manager = manager or UpgradeManager()
        messages = []
        sink = logger.add(messages.append, level="DEBUG", format="{message}")
        try:
            code = upgrade.run_upgrade(manager)
        finally:
            logger.remove(sink)
        return code, "".join(messages)

    return _run


def stashes(repo: Path) -> list[str]:
    return git("stash", "list", cwd=repo).splitlines()


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def make_old_stash(user: Path) -> None:
    (user / "tracked.txt").write_text("old experiment\n", encoding="utf-8")
    git("stash", "push", cwd=user)


def fail_command(manager: UpgradeManager, *prefix: str, output: str = "boom"):
    """Make commands starting with ``prefix`` fail; run the others for real."""
    real = manager.run_command

    def run_command(command):
        if command[: len(prefix)] == list(prefix):
            return False, output
        return real(command)

    manager.run_command = run_command
    return manager


@pytest.mark.parametrize("old_stash", [False, True])
def test_untracked_files_do_not_touch_the_stash(repos, run, old_stash) -> None:
    author, user = repos
    if old_stash:
        make_old_stash(user)
    (user / "notes.txt").write_text("untracked\n", encoding="utf-8")
    commit(author, "other.txt", "two\n")
    before = stashes(user)

    code, log = run()

    assert code == 0
    assert stashes(user) == before
    assert read(user / "tracked.txt") == "original\n"
    assert read(user / "other.txt") == "two\n"
    assert read(user / "notes.txt") == "untracked\n"
    assert EN["upgrade_complete"] in log
    assert EN["uncommitted"] not in log


def test_local_edits_are_restored_and_older_stashes_kept(repos, run) -> None:
    author, user = repos
    make_old_stash(user)
    (user / "tracked.txt").write_text("my edit\n", encoding="utf-8")
    commit(author, "other.txt", "two\n")

    code, log = run()

    assert code == 0
    assert read(user / "tracked.txt") == "my edit\n"
    assert read(user / "other.txt") == "two\n"
    assert len(stashes(user)) == 1
    assert "old experiment" in git("stash", "show", "-p", cwd=user)
    assert "Found 1 new commits" in log
    assert "my_key: keep" in read(user / "conf.yaml")
    assert "port:" in read(user / "conf.yaml")


def test_edited_model_dict_does_not_block_the_config_upgrade(repos, run) -> None:
    author, user = repos
    commit(author, "model_dict.json", "[]\n")
    git("pull", cwd=user)
    (user / "model_dict.json").write_text(
        '[{"name": "mao_pro"}, {"name": "mine"}]', encoding="utf-8"
    )
    (user / "conf.yaml").write_text(
        "system_config:\n  conf_version: 'v1.2.0'\n", encoding="utf-8"
    )

    code, _ = run()

    assert code == 0
    assert stashes(user) == []
    assert '"mine"' in read(user / "model_dict.json")
    assert "conf_version: 'v1.2.1'" in read(user / "conf.yaml")


def test_already_up_to_date(repos, run) -> None:
    code, log = run()

    assert code == 0
    assert EN["remote_ahead"] in log
    assert EN["no_submodules"] in log


def test_declining_changes_nothing(repos, run, monkeypatch) -> None:
    _, user = repos
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    assert run()[0] == 0
    assert read(user / "conf.yaml") == CONFIG
    assert not (user / "conf.yaml.backup").exists()


def test_closed_input_is_a_failure(repos, run, monkeypatch) -> None:
    def closed(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)

    assert run()[0] == 1


def test_git_must_be_installed(repos, run, monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)

    code, log = run()

    assert code == 1
    assert EN["git_not_found"] in log


def test_outside_a_repository(repos, run, tmp_path) -> None:
    _, user = repos
    shutil.rmtree(user / ".git", onerror=_make_writable)

    code, log = run()

    assert code == 1
    assert EN["not_git_repo"] in log


def _make_writable(function, path, _):
    os.chmod(path, 0o700)
    function(path)


def test_unpushed_commits_abort_before_anything_changes(repos, run) -> None:
    _, user = repos
    commit(user, "mine.txt", "local\n", push=False)
    (user / "tracked.txt").write_text("my edit\n", encoding="utf-8")

    code, log = run()

    assert code == 1
    assert "1 local commit(s) on 'main'" in log
    assert read(user / "tracked.txt") == "my edit\n"
    assert stashes(user) == []
    assert read(user / "conf.yaml") == CONFIG


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (("git", "status"), "Failed to check git status"),
        (("git", "stash", "push"), EN["stash_error"]),
    ],
)
def test_git_failures_before_pulling(repos, run, command, message) -> None:
    author, user = repos
    (user / "tracked.txt").write_text("my edit\n", encoding="utf-8")
    commit(author, "other.txt", "two\n")

    code, log = run(fail_command(UpgradeManager(), *command))

    assert code == 1
    assert message in log
    assert read(user / "tracked.txt") == "my edit\n"
    assert read(user / "other.txt") == "one\n"


def test_nothing_to_stash_means_nothing_to_pop(repos, run) -> None:
    _, user = repos
    make_old_stash(user)
    manager = UpgradeManager()
    real = manager.run_command

    def run_command(command):
        # Status reports a change that stash cannot save, as a dirty submodule does.
        if command[:2] == ["git", "status"]:
            return True, " m frontend\n"
        return real(command)

    manager.run_command = run_command

    code, _ = run(manager)

    assert code == 0
    assert len(stashes(user)) == 1
    assert read(user / "tracked.txt") == "original\n"


def test_failed_pull_restores_local_edits(repos, run) -> None:
    _, user = repos
    (user / "tracked.txt").write_text("my edit\n", encoding="utf-8")
    git("remote", "set-url", "origin", "does-not-exist", cwd=user)

    code, log = run()

    assert code == 1
    assert EN["pull_error"] in log
    assert read(user / "tracked.txt") == "my edit\n"
    assert stashes(user) == []
    assert read(user / "conf.yaml") == CONFIG


def test_branch_without_upstream(repos, run) -> None:
    _, user = repos
    git("checkout", "-b", "local-only", cwd=user)

    code, log = run()

    assert code == 1
    assert EN["pull_error"] in log


def test_commit_counts_unavailable_after_fetch(repos, run) -> None:
    author, user = repos
    commit(author, "other.txt", "two\n")

    code, log = run(fail_command(UpgradeManager(), "git", "rev-list"))

    assert code == 0
    assert read(user / "other.txt") == "two\n"
    assert "new commits" not in log


def test_interrupted_pull_still_restores_local_edits(repos, run) -> None:
    _, user = repos
    (user / "tracked.txt").write_text("my edit\n", encoding="utf-8")
    manager = UpgradeManager()
    real = manager.run_command

    def run_command(command):
        if command[:2] == ["git", "fetch"]:
            raise KeyboardInterrupt
        return real(command)

    manager.run_command = run_command

    with pytest.raises(KeyboardInterrupt):
        run(manager)

    assert read(user / "tracked.txt") == "my edit\n"
    assert stashes(user) == []


def test_conflicting_restore_keeps_the_stash_and_config(repos, run) -> None:
    author, user = repos
    (user / "tracked.txt").write_text("my edit\n", encoding="utf-8")
    commit(author, "tracked.txt", "their edit\n")

    code, log = run()

    assert code == 1
    assert EN["conflict_warning"] in log
    assert EN["upgrade_complete"] not in log
    assert len(stashes(user)) == 1
    assert read(user / "conf.yaml") == CONFIG


def test_missing_stash_entry_is_reported(repos, run) -> None:
    _, user = repos
    (user / "tracked.txt").write_text("my edit\n", encoding="utf-8")

    code, log = run(fail_command(UpgradeManager(), "git", "stash", "list"))

    assert code == 1
    assert EN["stash_missing"] in log
    assert len(stashes(user)) == 1


@pytest.mark.parametrize("failure", ["returns", "raises"])
def test_config_update_failure_is_reported(repos, run, failure) -> None:
    manager = UpgradeManager()

    def fail():
        if failure == "raises":
            raise OSError("read-only")
        return False

    manager.update_user_config = fail

    code, log = run(manager)

    assert code == 1
    assert EN["upgrade_complete"] not in log


@pytest.fixture
def with_submodule(repos, tmp_path):
    """Add a ``frontend`` submodule to the project and check it out."""
    author, user = repos
    bare, web_author = make_origin(tmp_path, "web")
    (web_author / "index.html").write_text("v1\n", encoding="utf-8")
    git("add", "-A", cwd=web_author)
    git("commit", "-m", "v1", cwd=web_author)
    git("push", "-u", "origin", "main", cwd=web_author)
    git("submodule", "add", str(bare), "frontend", cwd=author)
    git("commit", "-m", "add frontend", cwd=author)
    git("push", cwd=author)
    git("pull", cwd=user)
    git("submodule", "update", "--init", cwd=user)
    return author, user, web_author, bare


def publish_frontend(author: Path, web_author: Path) -> None:
    commit(web_author, "index.html", "v2\n")
    git("pull", "origin", "main", cwd=author / "frontend")
    git("add", "frontend", cwd=author)
    git("commit", "-m", "bump frontend", cwd=author)
    git("push", cwd=author)


def test_submodule_is_updated(with_submodule, run) -> None:
    author, user, web_author, _ = with_submodule
    publish_frontend(author, web_author)

    code, log = run()

    assert code == 0
    assert read(user / "frontend" / "index.html") == "v2\n"
    assert "Submodule updated: frontend" in log


def test_moved_submodule_url_is_synced(with_submodule, run, tmp_path) -> None:
    author, user, web_author, bare = with_submodule
    moved = tmp_path / "moved.git"
    bare.rename(moved)
    git("remote", "set-url", "origin", str(moved), cwd=web_author)
    git("remote", "set-url", "origin", str(moved), cwd=author / "frontend")
    git(
        "config",
        "--file",
        ".gitmodules",
        "submodule.frontend.url",
        str(moved),
        cwd=author,
    )
    git("add", ".gitmodules", cwd=author)
    publish_frontend(author, web_author)

    code, _ = run()

    assert code == 0
    assert read(user / "frontend" / "index.html") == "v2\n"


def test_submodule_failure_is_not_reported_as_success(with_submodule, run) -> None:
    _, user, _, _ = with_submodule

    code, log = run(fail_command(UpgradeManager(), "git", "submodule", "update"))

    assert code == 1
    assert EN["submodule_update_error"] in log
    assert EN["upgrade_complete"] not in log
    assert "port:" in read(user / "conf.yaml")


def test_script_needs_a_config(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["upgrade.py", "en"])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(ROOT / "upgrade.py"), run_name="__main__")

    logger.remove()
    logger.add(sys.stderr)
    assert error.value.code == 1


@pytest.mark.parametrize("reconfigurable", [True, False])
def test_script_exit_code(repos, monkeypatch, reconfigurable) -> None:
    class Console:
        def __init__(self):
            self.options = {}

        def write(self, text):
            pass

        def flush(self):
            pass

    console = Console()
    if reconfigurable:
        console.reconfigure = console.options.update
    monkeypatch.setattr(sys, "stdout", console)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(ROOT / "upgrade.py"), run_name="__main__")

    logger.remove()
    assert error.value.code == 0
    assert console.options == ({"errors": "replace"} if reconfigurable else {})
