"""Browser origin policy and log redaction."""

import pytest
from starlette.datastructures import Headers

from src.open_llm_vtuber.security import OriginPolicy
from src.open_llm_vtuber.utils.redact import REDACTED, redact


def _headers(origin=None, host="127.0.0.1:12393", **extra) -> Headers:
    raw = {"host": host, **extra}
    if origin is not None:
        raw["origin"] = origin
    return Headers(raw)


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        (None, "127.0.0.1:12393"),  # curl, the proxy, live-chat bridges
        ("http://127.0.0.1:12393", "127.0.0.1:12393"),
        # The bundled frontend dials 127.0.0.1 even when opened on localhost.
        ("http://localhost:12393", "127.0.0.1:12393"),
        ("http://[::1]:5173", "localhost:12393"),
        ("http://app.localhost", "127.0.0.1:12393"),
        ("file://", "127.0.0.1:12393"),  # desktop client
    ],
)
def test_local_pages_and_tools_are_allowed(origin, host) -> None:
    assert OriginPolicy("localhost").is_allowed(_headers(origin, host)) is True


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        ("https://evil.example", "127.0.0.1:12393"),
        ("null", "127.0.0.1:12393"),  # sandboxed iframe
        ("chrome-extension://abc", "127.0.0.1:12393"),
        ("http://192.168.1.9", "127.0.0.1:12393"),
        ("http://[broken", "127.0.0.1:12393"),
        # DNS rebinding: same origin, but the name is not this machine.
        ("http://evil.example:12393", "evil.example:12393"),
        ("http://evil.example", "[broken"),
    ],
)
def test_foreign_pages_are_rejected(origin, host) -> None:
    policy = OriginPolicy("localhost")
    assert policy.check(_headers(origin, host), "/client-ws") is False


def test_same_origin_on_the_lan_and_behind_a_proxy() -> None:
    lan = OriginPolicy("0.0.0.0")
    assert lan.is_allowed(_headers("http://192.168.1.5:80", "192.168.1.5:80"))
    assert lan.is_allowed(_headers("https://vt.example", "vt.example"))
    assert not lan.is_allowed(_headers("https://evil.example", "192.168.1.5"))

    local = OriginPolicy("127.0.0.1")
    proxied = _headers(
        "https://vt.example", "vt.example", **{"x-forwarded-proto": "https"}
    )
    assert local.is_allowed(proxied)
    assert local.is_allowed(_headers("http://10.0.0.2", "10.0.0.2"))


def test_packaged_desktop_client_with_a_null_origin_is_allowed() -> None:
    electron = "Mozilla/5.0 (Windows NT 10.0) Chrome/142.0 Electron/39.2 Safari/537.36"
    headers = {**_headers("null", "127.0.0.1:12393"), "user-agent": electron}
    assert OriginPolicy("localhost").is_allowed(headers)
    # The DNS rebinding guard still applies to it.
    rebound = {**headers, "host": "evil.example:12393"}
    assert not OriginPolicy("localhost").is_allowed(rebound)
    # The same User-Agent does not excuse an ordinary foreign origin.
    foreign = {**headers, "origin": "https://evil.example"}
    assert not OriginPolicy("localhost").is_allowed(foreign)
    # A browser can opt in explicitly, for a page opened straight from disk.
    assert OriginPolicy("localhost", ["null"]).is_allowed(_headers("null"))


def test_configured_origins_and_wildcard() -> None:
    policy = OriginPolicy("localhost", ["https://VT.example/"])
    assert policy.check(_headers("https://vt.example", "vt.example"), "/asr")
    assert not policy.is_allowed(_headers("https://other.example"))
    assert OriginPolicy("", ["*"]).is_allowed(_headers("https://anything.example"))


def test_redaction_masks_secrets_but_keeps_structure() -> None:
    config = {
        "llm_api_key": "sk-1",
        "SESSDATA": "cookie",
        "tencent": {"secret_id": "id", "secret_key": "k", "region": "r"},
        "keys": [{"token": "t", "access_token": "a", "empty_api_key": ""}],
        "max_tokens": 10,
        "tokens": "./tokens.txt",
        "api_keys": ("a", "b"),
        3: ("x", {"password": "p"}),
    }

    assert redact(config) == {
        "llm_api_key": REDACTED,
        "SESSDATA": REDACTED,
        "tencent": {"secret_id": REDACTED, "secret_key": REDACTED, "region": "r"},
        "keys": [{"token": REDACTED, "access_token": REDACTED, "empty_api_key": ""}],
        "max_tokens": 10,
        "tokens": "./tokens.txt",
        "api_keys": REDACTED,
        3: ["x", {"password": REDACTED}],
    }
    assert config["llm_api_key"] == "sk-1"
