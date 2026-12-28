"""A real server and a real browser for end-to-end tests.

The server runs in its own process from a throwaway copy of the project, so a
test never touches the developer's configuration, cache or chat history. Only
the model-backed engines are replaced (see ``tests/support/harness.py``).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.support.browser import launch_browser

ROOT = Path(__file__).resolve().parents[2]
CHARACTER_NAME = "Second Character"


@dataclass(frozen=True)
class Server:
    """A running harness server."""

    url: str
    root: Path

    @property
    def ws_url(self) -> str:
        """Return the client WebSocket address."""
        return self.url.replace("http", "ws", 1) + "/client-ws"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _copy_project(destination: Path) -> None:
    for name in (
        "config_templates",
        "frontend",
        "web_tool",
        "backgrounds",
        "avatars",
        "live2d-models/mao_pro",
    ):
        shutil.copytree(ROOT / name, destination / name, dirs_exist_ok=True)
    shutil.copy(ROOT / "model_dict.json", destination / "model_dict.json")
    shutil.copy(
        ROOT / "config_templates" / "conf.default.yaml", destination / "conf.yaml"
    )
    (destination / "characters").mkdir()
    (destination / "characters" / "second.yaml").write_text(
        "character_config:\n"
        f"  conf_name: {CHARACTER_NAME}\n"
        "  conf_uid: harness_second\n",
        encoding="utf-8",
    )


def _wait_until_serving(url: str, process: subprocess.Popen, log: Path) -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"{url}/live2d-models/info", timeout=2):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"Harness server did not start:\n{log.read_text()}")


@pytest.fixture(scope="session")
def server(tmp_path_factory) -> Server:
    """Serve the harness from a temporary project directory."""
    root = tmp_path_factory.mktemp("project")
    _copy_project(root)
    port = _free_port()
    log = root / "server.log"
    environment = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1")

    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "tests.support.harness", "--port", str(port)],
            cwd=root,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            _wait_until_serving(url, process, log)
            yield Server(url, root)
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()


@pytest.fixture(scope="module")
def browser():
    """One browser per test module.

    Playwright's synchronous API keeps an event loop running for as long as it
    is open, which would break asynchronous tests collected afterwards.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        instance = launch_browser(
            playwright,
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        yield instance
        instance.close()


@pytest.fixture
def context(browser, server):
    """A fresh browser profile pointed at the harness server."""
    new_context = browser.new_context(
        viewport={"width": 1440, "height": 900},
        permissions=["microphone", "camera"],
    )
    new_context.add_init_script(
        "if (location.pathname === '/' && !localStorage.getItem('wsUrl')) {"
        f" localStorage.setItem('wsUrl', JSON.stringify({json.dumps(server.ws_url)}));"
        f" localStorage.setItem('baseUrl', JSON.stringify({json.dumps(server.url)}));"
        "}"
    )
    yield new_context
    new_context.close()


@pytest.fixture
def page(context):
    """A page that fails the test on any uncaught JavaScript error."""
    errors: list[str] = []
    new_page = context.new_page()
    new_page.on("pageerror", lambda error: errors.append(str(error)))
    yield new_page
    assert errors == []
