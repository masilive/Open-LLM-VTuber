"""Approval of tool calls that ``mcp_tool_policy`` marks as ``confirm``.

The frontend has no approve button, so the user approves by replying "yes". A
held call is approved only by the next thing the user says, and only that exact
tool with those exact arguments, once. The words are checked here, never by the
model, so the model cannot approve its own calls.
"""

import json
import unicodedata
from typing import Any, Dict

APPROVAL_WORDS = frozenset(
    {
        "yes",
        "yes please",
        "yes go ahead",
        "go ahead",
        "approve",
        "approved",
        "allow",
        "allow it",
        "是",
        "是的",
        "可以",
        "同意",
        "允许",
        "はい",
        "네",
        "sí",
        "si",
        "oui",
        "ja",
        "да",
    }
)


def is_approval(text: str) -> bool:
    """Return whether a user message is nothing but an approval.

    Args:
        text: What the user typed or said.

    Returns:
        bool: True for an approval word, ignoring case and punctuation.
    """
    letters = "".join(
        char
        for char in (text or "").casefold()
        if not unicodedata.category(char).startswith("P")
    )
    return " ".join(letters.split()) in APPROVAL_WORDS


def format_call(tool_name: str, tool_input: Any) -> str:
    """Describe a tool call the same way everywhere it is shown or compared.

    Args:
        tool_name: Name of the tool.
        tool_input: Arguments of the call.

    Returns:
        str: The name followed by the arguments as JSON with sorted keys.
    """
    return f"{tool_name} {json.dumps(tool_input, sort_keys=True, ensure_ascii=False)}"


class ToolApprovals:
    """Calls waiting for, and calls given, the user's approval in one session."""

    def __init__(self) -> None:
        # Dictionaries keep the order the calls were requested in.
        self._held: Dict[str, None] = {}
        self._granted: Dict[str, None] = {}

    def hold(self, tool_name: str, tool_input: Any) -> None:
        """Remember a call until the user's next message."""
        self._held[format_call(tool_name, tool_input)] = None

    def take(self, tool_name: str, tool_input: Any) -> bool:
        """Use up the approval of a call.

        Returns:
            bool: Whether this exact call was approved and not yet run.
        """
        call = format_call(tool_name, tool_input)
        if call not in self._granted:
            return False
        del self._granted[call]
        return True

    def answer(self, text: str) -> None:
        """Apply the user's reply to the held calls.

        Args:
            text: What the user typed or said. Anything but an approval drops the
                held calls.
        """
        self._granted = self._held if is_approval(text) else {}
        self._held = {}

    def start_turn(self) -> None:
        """Drop held calls the user was not asked about in the last reply."""
        self._held = {}

    def end_turn(self) -> None:
        """Drop approvals the model did not use in the reply that got them."""
        self._granted = {}

    def clear(self) -> None:
        """Forget everything, for example when the conversation changes."""
        self._held = {}
        self._granted = {}

    def note(self) -> str:
        """Tell the model which calls the user has just approved.

        The model keeps only the text of earlier replies, so without this it
        would not know the arguments it has to repeat.

        Returns:
            str: An instruction naming the calls, or "" when there are none.
        """
        if not self._granted:
            return ""
        calls = "; ".join(self._granted)
        return (
            "[The user approved these tool calls. Make them now, with exactly "
            f"these arguments: {calls}]"
        )
