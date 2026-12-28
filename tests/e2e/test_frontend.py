"""User journeys through the shipped web client against the real server."""

import json
import re
import shutil

import pytest

from tests.e2e.conftest import CHARACTER_NAME
from tests.support.harness import FAIL_MARKER, SENTENCES, SLOW_MARKER

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

pytestmark = pytest.mark.e2e

REPLY = "".join(SENTENCES)


class Frames:
    """Messages exchanged over the page's WebSocket."""

    def __init__(self, page) -> None:
        self.sent: list[dict] = []
        self.received: list[dict] = []
        page.on("websocket", self._watch)

    def _watch(self, socket) -> None:
        socket.on("framesent", lambda data: self.sent.append(json.loads(data)))
        socket.on("framereceived", lambda data: self.received.append(json.loads(data)))

    def sent_types(self) -> list[str]:
        return [message["type"] for message in self.sent]


def _open(page, server):
    frames = Frames(page)
    page.goto(server.url)
    expect(page.get_by_role("button", name="Connection health")).to_contain_text(
        "Connected", timeout=30_000
    )
    # The client creates a chat once connected; typing before that is lost.
    expect(page.get_by_text("New Conversation Started")).to_be_visible(timeout=30_000)
    return frames


def _wait_for(page, condition, timeout_ms: int = 30_000) -> None:
    """Poll a condition on the test's side while the page keeps running."""
    for _ in range(timeout_ms // 100):
        if condition():
            return
        page.wait_for_timeout(100)
    raise AssertionError("condition was not met in time")


def _composer(page):
    return page.get_by_role("textbox", name="Type your message...")


def _say(page, text: str) -> None:
    _composer(page).fill(text)
    _composer(page).press("Enter")


def _reply(page):
    return page.get_by_role("region", name=re.compile(r"^Mao:"))


def _mine(page):
    return page.get_by_role("region", name=re.compile(r"^Me:"))


def test_typed_message_is_answered_and_spoken(page, server) -> None:
    frames = _open(page, server)

    expect(page.get_by_role("button", name="Send message")).to_be_disabled()
    _say(page, "hello there")

    expect(_mine(page)).to_contain_text("hello there")
    expect(_reply(page)).to_contain_text(REPLY, timeout=30_000)
    expect(page.get_by_role("button", name="Invite AI to speak")).to_be_visible()
    expect(_composer(page)).to_have_value("")
    assert "frontend-playback-complete" in frames.sent_types()


def test_send_button_submits_and_invite_prompts_a_reply(page, server) -> None:
    frames = _open(page, server)

    _composer(page).fill("using the button")
    page.get_by_role("button", name="Send message").click()
    expect(_reply(page)).to_contain_text(REPLY, timeout=30_000)
    expect(page.get_by_role("button", name="Invite AI to speak")).to_be_visible()

    # The invite button only speaks once the user has opted in.
    page.get_by_role("button", name="Settings").click()
    dialog = page.get_by_role("dialog", name="Settings")
    dialog.get_by_role("tab", name="Agent").click()
    dialog.get_by_text("Prompt AI to Speak via Raise Hand Button").click()
    dialog.get_by_role("button", name="Save").click()
    expect(dialog).to_have_count(0)

    page.get_by_role("button", name="Invite AI to speak").click()

    _wait_for(
        page,
        lambda: sum(m.get("type") == "audio" for m in frames.received)
        == 2 * len(SENTENCES),
    )
    assert "ai-speak-signal" in frames.sent_types()


def test_model_failure_is_shown_and_the_chat_keeps_working(page, server) -> None:
    _open(page, server)

    _say(page, f"please {FAIL_MARKER}")

    expect(
        page.get_by_role("status").filter(has_text="Error processing agent response")
    ).to_be_visible(timeout=30_000)
    expect(page.get_by_text("fake agent failure")).to_have_count(0)

    _say(page, "still there?")
    expect(_reply(page)).to_contain_text(REPLY, timeout=30_000)


def test_reply_can_be_interrupted(page, server) -> None:
    frames = _open(page, server)

    _say(page, f"tell me a story {SLOW_MARKER}")
    expect(_reply(page)).to_contain_text(SENTENCES[0], timeout=30_000)
    page.get_by_role("button", name="Interrupt AI").click()

    expect(page.get_by_role("button", name="Invite AI to speak")).to_be_visible()
    # Longer than the gap between two slow sentences.
    page.wait_for_timeout(2500)
    expect(_reply(page)).not_to_contain_text(SENTENCES[2])
    assert "interrupt-signal" in frames.sent_types()


def test_history_can_be_reopened_and_deleted(page, server) -> None:
    # Only this test's chats, so list positions are known.
    shutil.rmtree(server.root / "chat_history", ignore_errors=True)
    frames = _open(page, server)
    _say(page, "remember this one")
    expect(_reply(page)).to_contain_text(REPLY, timeout=30_000)

    page.get_by_role("button", name="New conversation").click()
    expect(page.get_by_text("No messages yet")).to_be_visible()

    page.get_by_role("button", name="Chat history").click()
    dialog = page.get_by_role("dialog", name="Chat History List")
    expect(dialog).to_be_visible()
    preview = dialog.get_by_text(REPLY)
    preview.click()
    dialog.get_by_role("button", name="Close").first.click()
    expect(_mine(page)).to_contain_text("remember this one")

    page.get_by_role("button", name="New conversation").click()
    expect(page.get_by_text("No messages yet")).to_be_visible()
    page.get_by_role("button", name="Chat history").click()
    expect(preview).to_have_count(1)
    # The entry's header, next to its preview, holds the delete button.
    preview.locator("xpath=..").get_by_role("button").click()
    expect(preview).to_have_count(0)
    assert "delete-history" in frames.sent_types()


def test_switching_character_preset(page, server) -> None:
    frames = _open(page, server)

    page.get_by_role("button", name="Settings").click()
    page.get_by_role("combobox", name="Character Preset").click()
    option = page.locator('[role="option"][data-value="second.yaml"]')
    expect(option).to_have_text(CHARACTER_NAME)
    option.click()
    page.get_by_role("button", name="Save").click()

    expect(page.get_by_role("dialog", name="Settings")).to_have_count(0)
    expect(page.get_by_text("New Conversation Started")).to_be_visible()
    _say(page, "who are you now?")
    expect(_reply(page)).to_contain_text(REPLY, timeout=30_000)
    assert {"type": "switch-config", "file": "second.yaml"} in frames.sent
    assert "config-switched" in [m["type"] for m in frames.received]


def test_settings_tabs_render_and_cancel_keeps_values(page, server) -> None:
    _open(page, server)
    page.get_by_role("button", name="Settings").click()
    dialog = page.get_by_role("dialog", name="Settings")

    for name in ("Live2D", "ASR", "TTS", "Agent", "About", "General"):
        dialog.get_by_role("tab", name=name).click()
        expect(dialog.get_by_role("tabpanel", name=name)).to_be_visible()

    address = dialog.get_by_role("textbox", name="WebSocket URL")
    address.fill("ws://127.0.0.1:9/client-ws")
    dialog.get_by_role("button", name="Cancel").click()
    expect(dialog).to_have_count(0)
    page.get_by_role("button", name="Settings").click()
    expect(address).to_have_value(server.ws_url)


def test_two_people_can_share_a_group_chat(context, page, server) -> None:
    other = context.new_page()
    _open(page, server)
    guest = _open(other, server)

    other.get_by_role("button", name="Group session").click()
    guest_id = next(
        m["client_uid"] for m in guest.received if m["type"] == "set-model-and-conf"
    )
    page.get_by_role("button", name="Group session").click()
    dialog = page.get_by_role("dialog", name="Group Management")
    dialog.get_by_role("textbox", name="Enter member UUID").fill(guest_id)
    dialog.get_by_role("button", name="Invite").click()

    expect(dialog).to_contain_text(guest_id)
    other_dialog = other.get_by_role("dialog", name="Group Management")
    expect(other_dialog).to_contain_text(guest_id)
    dialog.get_by_role("button", name="Close").first.click()
    other_dialog.get_by_role("button", name="Close").first.click()

    _say(page, "hello everyone")
    expect(_reply(other).first).to_contain_text(SENTENCES[0], timeout=30_000)
    other.close()


def test_view_tabs_and_modes(page, server) -> None:
    _open(page, server)

    for tab, prompt in (
        ("Camera", "Click to start camera"),
        ("Screen", "Click to start screen capture"),
        ("Browser", "No active browser session"),
    ):
        page.get_by_role("tab", name=tab).click()
        expect(page.get_by_role("tabpanel", name=tab)).to_contain_text(prompt)

    page.get_by_role("button", name="Mode Menu").click()
    expect(page.get_by_role("menuitemradio", name="Live Mode")).to_be_checked()
    page.keyboard.press("Escape")

    page.get_by_role("button", name="Collapse sidebar").click()
    expect(page.get_by_role("button", name="Chat history")).to_be_hidden()


def test_wrong_server_address_is_shown_and_can_be_corrected(browser, server) -> None:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    try:
        context.add_init_script(
            "if (!localStorage.getItem('wsUrl')) {"
            " localStorage.setItem('wsUrl', JSON.stringify('ws://127.0.0.1:9/client-ws'));"
            f" localStorage.setItem('baseUrl', JSON.stringify({json.dumps(server.url)}));"
            "}"
        )
        page = context.new_page()
        page.goto(server.url)
        health = page.get_by_role("button", name="Connection health")
        expect(health).not_to_contain_text("Connected", timeout=30_000)
        expect(page.get_by_role("button", name="Send message")).to_be_disabled()

        page.get_by_role("button", name="Settings").click()
        dialog = page.get_by_role("dialog", name="Settings")
        dialog.get_by_role("textbox", name="WebSocket URL").fill(server.ws_url)
        dialog.get_by_role("button", name="Save").click()

        expect(health).to_contain_text("Connected", timeout=30_000)
    finally:
        context.close()
