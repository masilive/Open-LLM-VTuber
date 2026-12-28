"""Origin and Host checks that keep other websites away from the local server.

Browsers apply CORS to ``fetch`` but not to WebSocket handshakes, so without a
server-side check any page the user visits could open ``ws://localhost`` and
drive the assistant. Non-browser clients send no ``Origin`` and are unaffected.
"""

from __future__ import annotations

import ipaddress
from typing import Iterable, Mapping
from urllib.parse import urlsplit

from loguru import logger

LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
PROXY_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-forwarded-proto")
LOOPBACK_ORIGIN_REGEX = (
    r"^(https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?|file://.*)$"
)


def _hostname(netloc: str) -> str:
    """Return the lower-case hostname of a ``host[:port]`` string."""
    try:
        return (urlsplit(f"//{netloc}").hostname or "").lower()
    except ValueError:
        return ""


def _is_loopback(hostname: str) -> bool:
    if hostname in LOOPBACK_NAMES or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _is_ip_address(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return True


class OriginPolicy:
    """Decide whether a browser-originated request may use a sensitive endpoint.

    A request is allowed when it has no ``Origin`` (not a browser), when the
    origin is same-host, a loopback page talking to a loopback server, a local
    desktop client (``file://``, or ``null`` from Electron), or listed in
    ``allowed_origins``. While the server only listens on loopback, the
    ``Host`` header must also name this machine, which defeats DNS rebinding.
    """

    def __init__(
        self, bind_host: str = "localhost", allowed_origins: Iterable[str] = ()
    ) -> None:
        """Create a policy.

        Args:
            bind_host: Address the server listens on.
            allowed_origins: Extra origins to trust, such as
                ``https://vtuber.example.com``. ``"*"`` disables the check.
        """
        self.bind_host = _hostname(bind_host) or bind_host.lower()
        self.allowed_origins = tuple(
            origin.rstrip("/").lower() for origin in allowed_origins
        )

    def is_allowed(self, headers: Mapping[str, str]) -> bool:
        """Return whether the request headers pass the policy.

        Args:
            headers: Case-insensitive request headers.

        Returns:
            True when the request may proceed.
        """
        origin = headers.get("origin")
        if origin is None or "*" in self.allowed_origins:
            return True
        origin = origin.rstrip("/").lower()
        if origin in self.allowed_origins:
            return True

        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        if parsed.scheme == "file":
            return True
        # Packaged Electron apps can send "null". So can a sandboxed frame on a
        # hostile site, but a web page cannot forge an Electron User-Agent.
        desktop_app = (
            origin == "null" and "electron/" in headers.get("user-agent", "").lower()
        )
        if parsed.scheme not in ("http", "https") and not desktop_app:
            return False

        host = headers.get("host", "").lower()
        host_name = _hostname(host)
        origin_name = _hostname(parsed.netloc)

        behind_proxy = any(headers.get(name) for name in PROXY_HEADERS)
        if _is_loopback(self.bind_host) and not behind_proxy:
            # A rebinding page reaches us under its own domain name.
            if not (_is_loopback(host_name) or _is_ip_address(host_name)):
                return False

        if desktop_app:
            return True
        if parsed.netloc == host:
            return True
        return _is_loopback(origin_name) and _is_loopback(host_name)

    def check(self, headers: Mapping[str, str], endpoint: str) -> bool:
        """Like :meth:`is_allowed`, logging how to permit a rejected origin.

        Args:
            headers: Case-insensitive request headers.
            endpoint: Endpoint name used in the log message.

        Returns:
            True when the request may proceed.
        """
        if self.is_allowed(headers):
            return True
        logger.warning(
            f"Rejected {endpoint} request from origin {headers.get('origin')!r} "
            f"(Host {headers.get('host')!r}). If you trust it, add it to "
            "system_config.allowed_origins in conf.yaml."
        )
        return False
