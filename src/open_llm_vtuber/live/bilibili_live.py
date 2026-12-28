"""BiliBili Live chat integration built on the optional ``blivedm`` library."""

from __future__ import annotations

import asyncio
import http.cookies
import os
import random
import sys
import traceback

import aiohttp
from loguru import logger

from .proxy_platform import DEFAULT_PROXY_URL, ProxyLivePlatform

BLIVEDM_INSTALL_HINT = (
    "BiliBili Live needs the blivedm library, which is not on PyPI. Install it "
    "with `uv pip install git+https://github.com/xfgryujk/blivedm.git` or clone "
    "it into the project's 'blivedm' folder, and run `uv sync --extra bilibili`."
)

# Import the blivedm library
try:
    # Add project root to path to enable imports
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))

    sys.path.insert(0, os.path.join(project_root, "blivedm"))

    import blivedm
    from blivedm.models import web as web_models
    from blivedm.handlers import BaseHandler

    BLIVEDM_AVAILABLE = True
except ImportError as e:
    logger.warning(f"blivedm import failed: {e}")
    logger.warning("BiliBili live functionality will not be available.")
    BaseHandler = object
    BLIVEDM_AVAILABLE = False


class BiliBiliLivePlatform(ProxyLivePlatform):
    """
    Implementation of LivePlatformInterface for BiliBili Live platform.
    Connects to a BiliBili live room and forwards danmaku messages to the VTuber.
    """

    def __init__(
        self,
        room_ids: list[int],
        sessdata: str = "",
        proxy_url: str = DEFAULT_PROXY_URL,
    ):
        """
        Initialize the BiliBili Live platform client.

        Args:
            room_ids: List of room IDs to monitor
            sessdata: Optional SESSDATA cookie value for authentication
            proxy_url: Open-LLM-VTuber proxy WebSocket URL

        Raises:
            ImportError: If blivedm is not installed.
            ValueError: If no room IDs are given.
        """
        if not BLIVEDM_AVAILABLE:
            raise ImportError(BLIVEDM_INSTALL_HINT)
        super().__init__(proxy_url)
        if not room_ids:
            raise ValueError("At least one BiliBili room ID is required")

        self._room_ids = room_ids
        self._sessdata = sessdata
        self._bilibili_session: aiohttp.ClientSession | None = None
        self._client: blivedm.BLiveClient | None = None
        self._forward_tasks: set[asyncio.Task] = set()

    def _init_session(self) -> None:
        """Initialize the BiliBili HTTP session with cookies if provided."""
        cookies = http.cookies.SimpleCookie()
        if self._sessdata:
            cookies["SESSDATA"] = self._sessdata
            cookies["SESSDATA"]["domain"] = "bilibili.com"

        self._bilibili_session = aiohttp.ClientSession()
        self._bilibili_session.cookie_jar.update_cookies(cookies)

    async def _stop_client(self) -> None:
        """Stop the BiliBili client once, if it was started."""
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.stop_and_close()
            except Exception as e:
                logger.warning(f"Error while stopping BiliBili client: {e}")

    async def disconnect(self) -> None:
        """
        Disconnect from the proxy server and stop the BiliBili client.
        """
        self._running = False
        await self._stop_client()

        if self._bilibili_session is not None:
            session, self._bilibili_session = self._bilibili_session, None
            await session.close()

        await super().disconnect()
        logger.info("Disconnected from BiliBili Live and proxy server")

    async def send_message(self, text: str) -> bool:
        """
        Send a text message to the VTuber through the proxy.
        Not used for BiliBili Live as we only receive messages, not send them.

        Args:
            text: The message text

        Returns:
            bool: Always False
        """
        # BiliBili Live platform only receives messages, doesn't send them back to the live room
        logger.warning(
            "BiliBili Live platform doesn't support sending messages back to the live room"
        )
        return False

    def _forward_danmaku(self, danmaku_text: str) -> None:
        """Forward one danmaku to the VTuber without blocking the client."""
        task = asyncio.create_task(self._send_to_proxy(danmaku_text))
        self._forward_tasks.add(task)
        task.add_done_callback(self._forward_tasks.discard)

    class VtuberHandler(BaseHandler):
        """
        Handler for BiliBili Live danmaku messages.
        """

        def __init__(self, platform):
            super().__init__()
            self.platform = platform

        def _on_danmaku(
            self, client: blivedm.BLiveClient, message: web_models.DanmakuMessage
        ):
            """
            Handle danmaku message from BiliBili Live.

            Args:
                client: The BiliBili Live client
                message: The danmaku message
            """
            logger.debug(f"[Room {client.room_id}] {message.uname}: {message.msg}")
            self.platform._forward_danmaku(message.msg)

        def _on_heartbeat(
            self, client: blivedm.BLiveClient, message: web_models.HeartbeatMessage
        ):
            """
            Handle heartbeat packet from BiliBili Live.

            Args:
                client: The BiliBili Live client
                message: The heartbeat message
            """
            logger.debug(
                f"[Room {client.room_id}] Heartbeat, popularity: {message.popularity}"
            )

    async def run(self) -> None:
        """
        Main entry point for running the BiliBili Live platform client.
        Connects to BiliBili Live rooms and the proxy, and starts monitoring danmaku.
        """
        receive_task = None
        try:
            self._running = True

            # Initialize HTTP session
            self._init_session()

            # Connect to the proxy
            if not await self.connect():
                logger.error("Failed to connect to proxy, exiting")
                return

            # Start background task for receiving messages from the proxy
            receive_task = asyncio.create_task(self.start_receiving())

            # Randomly select a room ID if multiple are provided
            room_id = random.choice(self._room_ids)

            # Create and start the BiliBili Live client
            self._client = blivedm.BLiveClient(room_id, session=self._bilibili_session)
            self._client.set_handler(self.VtuberHandler(self))
            self._client.start()

            logger.info(f"Connected to BiliBili Live room {room_id}")

            # Wait until stopped
            await self._client.join()

        except Exception as e:
            logger.error(f"Error in BiliBili Live run loop: {e}")
            logger.debug(traceback.format_exc())
        finally:
            # Ensure clean disconnect
            await self.disconnect()
            if receive_task is not None:
                receive_task.cancel()
                await asyncio.gather(receive_task, return_exceptions=True)
