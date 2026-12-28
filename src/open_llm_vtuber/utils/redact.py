"""Remove credentials from data before it is written to logs."""

from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"
_SECRET_KEY = re.compile(
    r"api_?keys?|secret|password|passwd|sessdata|authorization|cookie"
    r"|subscription_key|credential|(^|_)token$|(^|_)key$",
    re.IGNORECASE,
)


def redact(value: Any) -> Any:
    """Return a copy of ``value`` with secret mapping entries masked.

    Args:
        value: Any nesting of mappings, lists, tuples and scalars.

    Returns:
        The same shape with non-empty values under secret-looking keys replaced.
    """
    if isinstance(value, dict):
        return {
            key: REDACTED
            if item and isinstance(key, str) and _SECRET_KEY.search(key)
            else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value
