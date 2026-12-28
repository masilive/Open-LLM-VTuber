"""Translation providers against a fake HTTP transport."""

import hashlib
import hmac
import json
from datetime import datetime, timezone

import httpx
import pytest

from src.open_llm_vtuber.translate.deeplx import DeepLXTranslate
from src.open_llm_vtuber.translate.tencent import TencentTranslate
from src.open_llm_vtuber.translate.translate_factory import TranslateFactory
from src.open_llm_vtuber.translate.translate_interface import (
    TranslateInterface,
    TranslationError,
)


def _transport(translator, handler):
    """Route the translator's requests to ``handler``."""
    translator._client = httpx.Client(transport=httpx.MockTransport(handler))
    return translator


def _raise_connect_error(request):
    raise httpx.ConnectError("refused", request=request)


def test_interface_requires_an_implementation():
    class Incomplete(TranslateInterface):
        def translate(self, text):
            return super().translate(text)

    with pytest.raises(NotImplementedError):
        Incomplete().translate("x")


# --- DeepLX ------------------------------------------------------------------


def _deeplx(handler):
    return _transport(DeepLXTranslate("http://deeplx/v2/translate", "JA"), handler)


def test_deeplx_has_a_timeout():
    assert DeepLXTranslate("http://deeplx", "JA")._client.timeout.read == 10.0


def test_deeplx_joins_translations():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200, json={"translations": [{"text": "a"}, {"text": "b"}]}
        )

    assert _deeplx(handler).translate("hello") == "a b"
    assert requests[0].headers["content-type"] == "application/json"
    assert json.loads(requests[0].content) == {
        "text": ["hello"],
        "target_lang": "JA",
    }


@pytest.mark.parametrize(
    "handler",
    [
        _raise_connect_error,
        lambda request: httpx.Response(503),
        lambda request: httpx.Response(200, text="<html>"),
        lambda request: httpx.Response(200, json={"code": 1}),
        lambda request: httpx.Response(200, json=["x"]),
    ],
    ids=["unreachable", "http-error", "not-json", "no-translations", "wrong-shape"],
)
def test_deeplx_failures_raise_translation_error(handler):
    with pytest.raises(TranslationError, match="DeepLX translation failed"):
        _deeplx(handler).translate("hello")


# --- Tencent -----------------------------------------------------------------


def _tencent(handler=None):
    translator = TencentTranslate(
        "id", "secret", region="ap-guangzhou", source_lang="zh", target_lang="ja"
    )
    return _transport(translator, handler) if handler else translator


def test_tencent_has_a_timeout():
    assert _tencent()._client.timeout.read == 10.0


def test_tencent_signs_the_body_it_sends():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"Response": {"TargetText": "yes"}})

    assert _tencent(handler).translate("你好") == "yes"

    request = requests[0]
    assert json.loads(request.content) == {
        "SourceText": "你好",
        "Source": "zh",
        "Target": "ja",
        "ProjectId": 0,
    }
    assert request.headers["X-TC-Action"] == "TextTranslate"
    assert request.headers["X-TC-Region"] == "ap-guangzhou"

    # Recompute the TC3 signature independently from what was sent.
    timestamp = int(request.headers["X-TC-Timestamp"])
    date = datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d")
    authorization = request.headers["Authorization"]
    assert f"Credential=id/{date}/tmt/tc3_request" in authorization
    canonical = "\n".join(
        [
            "POST",
            "/",
            "",
            "content-type:application/json; charset=utf-8\n"
            "host:tmt.tencentcloudapi.com\nx-tc-action:texttranslate\n",
            "content-type;host;x-tc-action",
            hashlib.sha256(request.content).hexdigest(),
        ]
    )
    to_sign = "\n".join(
        [
            "TC3-HMAC-SHA256",
            str(timestamp),
            f"{date}/tmt/tc3_request",
            hashlib.sha256(canonical.encode()).hexdigest(),
        ]
    )
    key = b"TC3secret"
    for part in (date, "tmt", "tc3_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    expected = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    assert authorization.endswith(f"Signature={expected}")


@pytest.mark.parametrize(
    "handler, message",
    [
        (
            lambda request: httpx.Response(
                200, json={"Response": {"Error": {"Code": "AuthFailure"}}}
            ),
            "AuthFailure",
        ),
        (
            lambda request: httpx.Response(200, json={"Response": {"Error": {}}}),
            "unknown error",
        ),
        (lambda request: httpx.Response(500), "Tencent translation failed"),
        (lambda request: httpx.Response(200, json={}), "Tencent translation failed"),
        (_raise_connect_error, "refused"),
    ],
    ids=["api-error", "error-without-code", "http-error", "wrong-shape", "unreachable"],
)
def test_tencent_failures_raise_translation_error(handler, message):
    with pytest.raises(TranslationError, match=message):
        _tencent(handler).translate("hello")


@pytest.mark.parametrize(
    "token, region, expected", [("sts", "", ("sts", None)), ("", "r", (None, "r"))]
)
def test_tencent_optional_headers(token, region, expected):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"Response": {"TargetText": ""}})

    translator = TencentTranslate("id", "secret", token=token, region=region)
    _transport(translator, handler).translate("x")

    headers = requests[0].headers
    assert (headers.get("X-TC-Token"), headers.get("X-TC-Region")) == expected


# --- Factory -----------------------------------------------------------------


def test_factory_builds_deeplx():
    translator = TranslateFactory.get_translator(
        "DeepLX", {"deeplx_api_endpoint": "http://e", "deeplx_target_lang": "JA"}
    )

    assert isinstance(translator, DeepLXTranslate)
    assert (translator.api_endpoint, translator.target_lang) == ("http://e", "JA")


def test_factory_builds_tencent():
    translator = TranslateFactory.get_translator(
        "tencent",
        {
            "secret_id": "i",
            "secret_key": "k",
            "region": "r",
            "source_lang": "en",
            "target_lang": "ja",
        },
    )

    assert isinstance(translator, TencentTranslate)
    assert translator.secret_key == "k"
    assert translator.source_lang == "en"


def test_factory_rejects_unknown_providers():
    with pytest.raises(ValueError, match="Unsupported translate provider"):
        TranslateFactory.get_translator("babelfish", {})
