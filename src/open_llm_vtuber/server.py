"""
Open-LLM-VTuber Server
========================
This module contains the WebSocket server for Open-LLM-VTuber, which handles
the WebSocket connections, serves static files, and manages the web tool.
It uses FastAPI for the server and Starlette for static file serving.
"""

import asyncio
import gzip
import os
import re
import shutil
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles as StarletteStaticFiles

from .routes import init_client_ws_route, init_webtool_routes, init_proxy_route
from .security import LOOPBACK_ORIGIN_REGEX, OriginPolicy
from .service_context import ServiceContext
from .config_manager.utils import Config

COMPRESSIBLE = (".js", ".css", ".html", ".json", ".svg", ".wasm", ".txt")
MIN_COMPRESS_BYTES = 1024
MAX_COMPRESS_BYTES = 16 * 1024 * 1024
# Vite puts an 8 character content hash in the names of its bundles.
_HASHED_ASSET = re.compile(r"-[A-Za-z0-9_-]{8}\.(js|css)$")
# Compressed bodies keyed by file path, valid while the file's ETag is unchanged.
_gzip_cache: dict[str, tuple[str, bytes]] = {}


def _accepts_gzip(header: str) -> bool:
    for item in header.lower().split(","):
        name, _, params = item.strip().partition(";")
        if name.strip() == "gzip":
            return params.replace(" ", "") not in ("q=0", "q=0.0")
    return False


def _read_compressed(path: str) -> bytes:
    with open(path, "rb") as file:
        return gzip.compress(file.read(), compresslevel=6, mtime=0)


# Create a custom StaticFiles class that adds CORS headers
class CORSStaticFiles(StarletteStaticFiles):
    """
    Static files handler that adds CORS headers to all responses.
    Needed because Starlette StaticFiles might bypass standard middleware.
    """

    async def get_response(self, path: str, scope):
        # A UNC or drive path would make the file lookup leave this directory,
        # and on Windows contact a remote host (CVE-2026-48818).
        if path.startswith(("/", "\\")) or os.path.splitdrive(path)[0]:
            return Response("Not Found", status_code=404)
        response = await super().get_response(path, scope)

        # Add CORS headers to all responses
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "*"

        if path.endswith(".js"):
            response.headers["Content-Type"] = "application/javascript"

        return await self._compress(response, Headers(scope=scope), scope)

    async def _compress(
        self, response: Response, request_headers: Headers, scope
    ) -> Response:
        """Serve large text and wasm files gzip-encoded, compressing each once."""
        if not isinstance(response, FileResponse) or response.status_code != 200:
            return response
        file_path = str(response.path)
        if not file_path.lower().endswith(COMPRESSIBLE):
            return response
        size = response.stat_result.st_size
        if not MIN_COMPRESS_BYTES <= size <= MAX_COMPRESS_BYTES:
            return response

        response.headers["Vary"] = "Accept-Encoding"
        if _HASHED_ASSET.search(file_path):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        if (
            scope["method"] != "GET"
            or "range" in request_headers
            or not _accepts_gzip(request_headers.get("accept-encoding", ""))
        ):
            return response

        etag = response.headers["etag"]
        cached = _gzip_cache.get(file_path)
        if cached is None or cached[0] != etag:
            cached = (etag, await asyncio.to_thread(_read_compressed, file_path))
            _gzip_cache[file_path] = cached
        headers = {
            key: value
            for key, value in response.headers.items()
            if key.lower() not in ("content-length", "accept-ranges")
        }
        headers["content-encoding"] = "gzip"
        return Response(cached[1], headers=headers)


class AvatarStaticFiles(CORSStaticFiles):
    """
    Avatar files handler with security restrictions and CORS headers
    """

    async def get_response(self, path: str, scope):
        allowed_extensions = (".jpg", ".jpeg", ".png", ".gif", ".svg")
        if not any(path.lower().endswith(ext) for ext in allowed_extensions):
            return Response("Forbidden file type", status_code=403)
        response = await super().get_response(path, scope)
        # An SVG opened directly is a document; keep it from running script.
        response.headers["Content-Security-Policy"] = "script-src 'none'; sandbox"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response


class WebSocketServer:
    """
    API server for Open-LLM-VTuber. This contains the websocket endpoint for the client, hosts the web tool, and serves static files.

    Creates and configures a FastAPI app, registers all routes
    (WebSocket, web tools, proxy) and mounts static assets with CORS.

    Args:
        config (Config): Application configuration containing system settings.
        default_context_cache (ServiceContext, optional):
            Pre‑initialized service context for sessions' service context to reference to.
            **If omitted, `initialize()` method needs to be called to load service context.**

    Notes:
        - If default_context_cache is omitted, call `await initialize()` to load service context cache.
        - Use `clean_cache()` to clear and recreate the local cache directory.
    """

    def __init__(self, config: Config, default_context_cache: ServiceContext = None):
        self.app = FastAPI(
            title="Open-LLM-VTuber Server", lifespan=self._lifespan
        )  # Added title for clarity
        self.config = config
        self.default_context_cache = (
            default_context_cache or ServiceContext()
        )  # Use provided context or initialize a new empty one waiting to be loaded
        # It will be populated during the initialize method call

        system_config = config.system_config
        origin_policy = OriginPolicy(system_config.host, system_config.allowed_origins)

        # Cross-origin API reads are limited to local pages and configured origins.
        # Static asset handlers add their own permissive headers.
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=list(system_config.allowed_origins),
            allow_origin_regex=LOOPBACK_ORIGIN_REGEX,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Include routes, passing the context instance
        # The context will be populated during the initialize step
        self.app.include_router(
            init_client_ws_route(
                default_context_cache=self.default_context_cache,
                origin_policy=origin_policy,
            ),
        )
        self.app.include_router(
            init_webtool_routes(
                default_context_cache=self.default_context_cache,
                origin_policy=origin_policy,
            ),
        )

        # Initialize and include proxy routes if proxy is enabled
        if system_config.enable_proxy:
            # A wildcard bind address is not a connectable destination.
            host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(
                system_config.host, system_config.host
            )
            if ":" in host:
                host = f"[{host}]"
            server_url = f"ws://{host}:{system_config.port}/client-ws"
            self.app.include_router(
                init_proxy_route(server_url=server_url, origin_policy=origin_policy),
            )

        # Mount cache directory first (to ensure audio file access)
        if not os.path.exists("cache"):
            os.makedirs("cache")
        self.app.mount(
            "/cache",
            CORSStaticFiles(directory="cache"),
            name="cache",
        )

        # Mount static files with CORS-enabled handlers
        self.app.mount(
            "/live2d-models",
            CORSStaticFiles(directory="live2d-models"),
            name="live2d-models",
        )
        self.app.mount(
            "/bg",
            CORSStaticFiles(directory="backgrounds"),
            name="backgrounds",
        )
        self.app.mount(
            "/avatars",
            AvatarStaticFiles(directory="avatars"),
            name="avatars",
        )

        # Mount web tool directory separately from frontend
        self.app.mount(
            "/web-tool",
            CORSStaticFiles(directory="web_tool", html=True),
            name="web_tool",
        )

        # Mount main frontend last (as catch-all)
        self.app.mount(
            "/",
            CORSStaticFiles(directory="frontend", html=True),
            name="frontend",
        )

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI):
        """Release the shared engines when the server shuts down."""
        yield
        await self.default_context_cache.close()

    async def initialize(self):
        """Asynchronously load the service context from config.
        Calling this function is needed if default_context_cache was not provided to the constructor."""
        await self.default_context_cache.load_from_config(self.config)

    @staticmethod
    def clean_cache():
        """Clean the cache directory by removing and recreating it."""
        cache_dir = "cache"
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
            os.makedirs(cache_dir)
