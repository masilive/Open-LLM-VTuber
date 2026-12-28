"""Chat group membership, notifications and response waiting."""

import asyncio
import json

import pytest

from src.open_llm_vtuber.chat_group import (
    ChatGroupManager,
    broadcast_to_group,
    handle_client_disconnect,
    handle_group_operation,
)
from src.open_llm_vtuber.message_handler import MessageHandler


class Socket:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[dict] = []
        self.fail = fail

    async def send_text(self, payload: str) -> None:
        if self.fail:
            raise RuntimeError("closed")
        self.sent.append(json.loads(payload))


def _manager(*uids: str) -> ChatGroupManager:
    manager = ChatGroupManager()
    manager.client_group_map.update({uid: "" for uid in uids})
    return manager


def test_invite_rules() -> None:
    manager = _manager("a", "b", "c")
    assert manager.add_client_to_group("a", "a")[0] is False
    assert manager.add_client_to_group("a", "ghost")[0] is False
    assert manager.add_client_to_group("a", "b")[0] is True
    assert manager.add_client_to_group("c", "b")[0] is False
    assert manager.add_client_to_group("a", "c")[0] is True
    assert set(manager.get_group_members("c")) == {"a", "b", "c"}
    assert manager.get_group_by_id("group_a").owner_uid == "a"


def test_owner_leaving_hands_over_and_can_start_a_second_group() -> None:
    manager = _manager("a", "b", "c", "d")
    manager.add_client_to_group("a", "b")
    manager.add_client_to_group("a", "c")

    assert manager.remove_client_from_group("a", "a")[0] is True
    assert manager.get_client_group("b").owner_uid == "b"

    # The old group keeps its id, so the former owner gets a new one.
    assert manager.add_client_to_group("a", "d")[0] is True
    assert set(manager.get_group_members("a")) == {"a", "d"}
    assert set(manager.get_group_members("b")) == {"b", "c"}
    assert manager.remove_client_from_group("b", "c")[0] is True
    assert manager.get_group_members("b") == []


def test_remove_permissions_and_unknown_targets() -> None:
    manager = _manager("a", "b", "c")
    manager.add_client_to_group("a", "b")
    manager.add_client_to_group("a", "c")
    assert manager.remove_client_from_group("b", "c")[0] is False
    assert manager.remove_client_from_group("a", "ghost")[0] is False


def test_disconnect_dissolves_a_two_person_group() -> None:
    manager = _manager("a", "b", "c")
    manager.add_client_to_group("a", "b")

    assert set(manager.remove_client("a")) == {"a", "b"}
    assert manager.groups == {}
    assert manager.add_client_to_group("c", "b")[0] is True
    assert manager.remove_client("nobody") == []


def test_cleanup_drops_disconnected_clients_only() -> None:
    manager = _manager("a", "b", "c")
    manager.add_client_to_group("a", "b")
    manager.add_client_to_group("a", "c")
    manager.cleanup_disconnected_clients({"a", "b"})
    assert set(manager.get_group_members("a")) == {"a", "b"}


@pytest.mark.asyncio
async def test_group_operations_notify_everyone_affected() -> None:
    manager = _manager("a", "b", "c")
    sockets = {uid: Socket() for uid in "abc"}
    updates = []

    async def update(socket, uid):
        updates.append(uid)

    async def run(operation, actor, target):
        await handle_group_operation(operation, actor, target, manager, sockets, update)

    await run("add-client-to-group", "a", "b")
    await run("add-client-to-group", "a", "c")
    assert sockets["b"].sent[0]["message"] == "You have been invited to the group by a"
    assert "Member c was added to the group" in [
        m["message"] for m in sockets["b"].sent
    ]

    await run("remove-client-from-group", "a", "c")
    assert sockets["c"].sent[-1]["message"] == "You have been removed from the group"
    assert sockets["b"].sent[-1]["message"] == "Member c was removed from the group"

    await run("remove-client-from-group", "b", "a")
    assert sockets["b"].sent[-1]["success"] is False
    await run("add-client-to-group", "a", "")
    assert {"a", "b", "c"} <= set(updates)


@pytest.mark.asyncio
async def test_unreachable_members_do_not_break_operations() -> None:
    manager = _manager("a", "b", "c")
    sockets = {"a": Socket(), "b": Socket(fail=True), "c": Socket(fail=True)}

    async def update(socket, uid):
        await socket.send_text("{}")

    await handle_group_operation(
        "add-client-to-group", "a", "b", manager, sockets, update
    )
    await handle_group_operation(
        "add-client-to-group", "a", "c", manager, sockets, update
    )
    await handle_group_operation(
        "remove-client-from-group", "a", "c", manager, sockets, update
    )
    await handle_client_disconnect("a", manager, sockets, update)

    assert manager.get_client_group("b") is None


@pytest.mark.asyncio
async def test_disconnect_informs_remaining_members() -> None:
    manager = _manager("a", "b")
    sockets = {"a": Socket(), "b": Socket()}
    manager.add_client_to_group("a", "b")

    async def update(socket, uid):
        return None

    await handle_client_disconnect("a", manager, sockets, update)

    assert sockets["b"].sent == [
        {
            "type": "group-operation-result",
            "success": True,
            "message": "Member a disconnected",
        }
    ]


@pytest.mark.asyncio
async def test_broadcast_skips_excluded_missing_and_failing_members() -> None:
    sockets = {"a": Socket(), "b": Socket(fail=True), "c": Socket()}
    members = ["a", "b", "c", "gone"]

    await broadcast_to_group(members, {"type": "x"}, sockets, exclude_uid="c")

    assert sockets["a"].sent == [{"type": "x"}]
    assert sockets["c"].sent == []


@pytest.mark.asyncio
async def test_every_waiter_receives_the_response() -> None:
    handler = MessageHandler()
    first = asyncio.create_task(handler.wait_for_response("c", "done"))
    second = asyncio.create_task(handler.wait_for_response("c", "done"))
    await asyncio.sleep(0)

    handler.handle_message("c", {"type": "done", "n": 1})

    assert await first == await second == {"type": "done", "n": 1}
    assert "c" not in handler._response_events
    assert "c" not in handler._response_data


@pytest.mark.asyncio
async def test_timeout_leaves_other_waiters_and_cleanup_releases_them() -> None:
    handler = MessageHandler()
    patient = asyncio.create_task(handler.wait_for_response("c", "done"))
    other = asyncio.create_task(handler.wait_for_response("c", "other", "id"))
    await asyncio.sleep(0)

    assert await handler.wait_for_response("c", "done", timeout=0.01) is None
    assert not patient.done()

    handler.cleanup_client("c")
    handler.cleanup_client("c")

    assert await patient is None and await other is None
    assert "c" not in handler._response_events


@pytest.mark.parametrize(
    "message",
    [{}, {"type": ""}, {"type": ["done"]}, {"type": "done", "request_id": {}}],
)
def test_malformed_messages_are_ignored(message) -> None:
    handler = MessageHandler()
    handler.handle_message("c", message)
    assert handler._response_events == {}


@pytest.mark.asyncio
async def test_refused_invite_only_informs_the_initiator() -> None:
    manager = _manager("a", "b", "c")
    manager.add_client_to_group("a", "b")
    sockets = {uid: Socket() for uid in "abc"}

    async def update(socket, uid):
        return None

    await handle_group_operation(
        "add-client-to-group", "c", "b", manager, sockets, update
    )

    assert sockets["c"].sent[-1]["success"] is False
    assert sockets["b"].sent == []


def test_response_without_a_waiter_is_not_stored() -> None:
    handler = MessageHandler()
    handler.handle_message("c", {"type": "done"})
    assert handler._response_data == {}
