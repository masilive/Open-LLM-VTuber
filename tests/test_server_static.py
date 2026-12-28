"""Static file serving, security headers and server assembly."""

import gzip
import os

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.open_llm_vtuber.server import WebSocketServer, _accepts_gzip
from tests.support.harness import build_config, build_server

SCRIPT = "console.log('hello');\n" * 200


@pytest.fixture
def assets(project_dir):
    folder = project_dir / "frontend" / "assets"
    (folder / "index-AbCd1234.js").write_bytes(SCRIPT.encode())
    (folder / "plain.css").write_text("a{}\n" * 600, encoding="utf-8")
    (folder / "tiny.js").write_text("1", encoding="utf-8")
    (folder / "image.png").write_bytes(b"0" * 4096)
    return folder


@pytest.fixture
def client(assets):
    server = build_server(build_config(12393))
    with TestClient(server.app, base_url="http://127.0.0.1") as test_client:
        yield test_client


def _raw(client, path, method="GET", **headers):
    headers.setdefault("accept_encoding", "gzip")
    named = {key.replace("_", "-"): value for key, value in headers.items()}
    with client.stream(method, path, headers=named) as response:
        return response, b"".join(response.iter_raw())


def test_large_text_assets_are_compressed_and_recompressed_on_change(
    client, assets
) -> None:
    path = "/assets/index-AbCd1234.js"
    response, body = _raw(client, path)
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["content-type"] == "application/javascript"
    assert "immutable" in response.headers["cache-control"]
    assert "Accept-Encoding" in response.headers["vary"].split(", ")
    assert int(response.headers["content-length"]) == len(body) < len(SCRIPT)
    assert gzip.decompress(body).decode() == SCRIPT
    assert _raw(client, path)[1] == body

    file = assets / "index-AbCd1234.js"
    file.write_bytes((SCRIPT + "// changed\n").encode())
    os.utime(file, (file.stat().st_atime, file.stat().st_mtime + 5))
    assert gzip.decompress(_raw(client, path)[1]).endswith(b"// changed\n")

    css, _ = _raw(client, "/assets/plain.css")
    assert css.headers["content-encoding"] == "gzip"
    assert "cache-control" not in css.headers


@pytest.mark.parametrize(
    ("path", "method", "headers"),
    [
        ("/assets/index-AbCd1234.js", "GET", {"accept_encoding": "identity"}),
        ("/assets/index-AbCd1234.js", "GET", {"accept_encoding": "gzip;q=0"}),
        ("/assets/index-AbCd1234.js", "GET", {"range": "bytes=0-9"}),
        ("/assets/index-AbCd1234.js", "HEAD", {}),
        ("/assets/tiny.js", "GET", {}),
        ("/assets/image.png", "GET", {}),
        ("/assets/missing.js", "GET", {}),
    ],
)
def test_other_responses_are_left_uncompressed(client, path, method, headers) -> None:
    response, _ = _raw(client, path, method, **headers)
    assert "content-encoding" not in response.headers


def test_conditional_requests_stay_not_modified(client) -> None:
    path = "/assets/index-AbCd1234.js"
    etag = _raw(client, path)[0].headers["etag"]
    assert _raw(client, path, if_none_match=etag)[0].status_code == 304


def test_accept_encoding_parsing() -> None:
    assert _accepts_gzip("br, GZIP ;q=0.5")
    assert not _accepts_gzip("gzip; q=0.0")
    assert not _accepts_gzip("")


@pytest.mark.parametrize(
    "path",
    [
        "/live2d-models/%5C%5Cattacker%5Cshare%5Cfile.png",
        "/bg/%5Cetc%5Cpasswd",
        "/cache/%2F%2Fattacker%2Fshare",
    ],
)
def test_paths_that_leave_the_directory_are_not_looked_up(client, path) -> None:
    assert client.get(path).status_code == 404


def test_avatars_allow_images_only_and_cannot_run_script(client, project_dir) -> None:
    (project_dir / "avatars" / "a.svg").write_text("<svg/>", encoding="utf-8")
    (project_dir / "avatars" / "a.html").write_text("<p>", encoding="utf-8")

    svg = client.get("/avatars/a.svg")
    assert svg.headers["content-security-policy"] == "script-src 'none'; sandbox"
    assert svg.headers["x-content-type-options"] == "nosniff"
    assert client.get("/avatars/a.html").status_code == 403


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        ("http://localhost:5173", True),
        ("https://vt.example", True),
        ("https://evil.example", False),
    ],
)
def test_api_responses_are_readable_by_local_and_configured_pages(
    project_dir, origin, allowed
) -> None:
    config = build_config(12393)
    config.system_config.allowed_origins = ["https://vt.example"]
    with TestClient(build_server(config).app, base_url="http://127.0.0.1") as client:
        response = client.get("/live2d-models/info", headers={"origin": origin})

    assert response.headers.get("access-control-allow-origin") == (
        origin if allowed else None
    )


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("0.0.0.0", "ws://127.0.0.1:12393/client-ws"),
        ("::", "ws://[::1]:12393/client-ws"),
        ("localhost", "ws://localhost:12393/client-ws"),
    ],
)
def test_proxy_is_mounted_with_a_connectable_address(
    project_dir, monkeypatch, host, expected
) -> None:
    from src.open_llm_vtuber import server as server_module

    urls = []
    real = server_module.init_proxy_route

    def record(server_url, origin_policy):
        urls.append(server_url)
        return real(server_url, origin_policy)

    monkeypatch.setattr(server_module, "init_proxy_route", record)
    config = build_config(12393)
    config.system_config.host = host
    config.system_config.enable_proxy = True

    app = build_server(config).app

    assert urls == [expected]
    # Only a mounted route can answer with the origin policy's close code.
    with TestClient(app, base_url="http://127.0.0.1") as client:
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(
                "/proxy-ws", headers={"origin": "https://evil.example"}
            ):
                pass
    assert closed.value.code == 1008


@pytest.mark.asyncio
async def test_initialize_loads_and_shutdown_closes_the_context(project_dir) -> None:
    events = []

    class Context:
        async def load_from_config(self, config):
            events.append(("load", config))

        async def close(self):
            events.append(("close", None))

    (project_dir / "cache").rmdir()
    config = build_config(12393)
    server = WebSocketServer(config, default_context_cache=Context())
    await server.initialize()
    with TestClient(server.app):
        pass

    assert events == [("load", config), ("close", None)]
    assert (project_dir / "cache").is_dir()


def test_clean_cache_empties_the_folder(project_dir) -> None:
    (project_dir / "cache" / "old.wav").write_bytes(b"x")
    WebSocketServer.clean_cache()
    assert list((project_dir / "cache").iterdir()) == []

    (project_dir / "cache").rmdir()
    WebSocketServer.clean_cache()
    assert not (project_dir / "cache").exists()


def test_server_without_a_context_creates_an_empty_one(project_dir) -> None:
    server = WebSocketServer(build_config(12393))
    assert server.default_context_cache.config is None
