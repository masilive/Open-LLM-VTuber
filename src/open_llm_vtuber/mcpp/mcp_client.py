"""MCP Client for Open-LLM-Vtuber."""

import asyncio
from datetime import timedelta
from typing import Any, Callable, Dict, List

from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool

from .server_registry import ServerRegistry

DEFAULT_TIMEOUT = timedelta(seconds=30)
PING_TIMEOUT_SECONDS = 2.0


class _ServerConnection:
    """A connection to one MCP server, owned by a dedicated task.

    The MCP SDK's context managers must be entered and exited by the same task.
    Conversation turns, tool calls and disconnect cleanup all run in different
    tasks, so this object keeps the contexts inside a task of its own.
    """

    def __init__(self, params: StdioServerParameters, timeout: timedelta) -> None:
        """Start connecting to a server in the background.

        Args:
            params: How to launch the stdio server.
            timeout: Read timeout for requests to the server.
        """
        self.session: ClientSession | None = None
        self.error: Exception | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run(params, timeout))
        # A task cancelled before its first step never runs the finally block.
        self._task.add_done_callback(lambda _: self._ready.set())

    async def _run(self, params: StdioServerParameters, timeout: timedelta) -> None:
        """Hold the server's context managers open until asked to stop."""
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(
                    read, write, read_timeout_seconds=timeout
                ) as session:
                    await session.initialize()
                    self.session = session
                    self._ready.set()
                    await self._stop.wait()
        except Exception as e:
            self.error = e
            logger.debug(f"MCPC: Server connection ended with: {e}")
        finally:
            self.session = None

    async def wait_ready(self) -> ClientSession:
        """Wait until the server is initialized.

        Returns:
            ClientSession: The initialized session.

        Raises:
            ConnectionError: If the server could not be started.
        """
        await self._ready.wait()
        if self.session is None:
            raise ConnectionError("MCP server connection failed") from self.error
        return self.session

    async def is_alive(self) -> bool:
        """Check whether the server still answers."""
        if self.session is None:
            return False
        try:
            await asyncio.wait_for(self.session.send_ping(), PING_TIMEOUT_SECONDS)
        except Exception:
            return False
        return True

    async def close(self) -> None:
        """Stop the server and wait until its resources are released."""
        self._stop.set()
        if not self._ready.is_set():
            # Still initializing: the stop event is not being watched yet.
            self._task.cancel()
        await asyncio.wait({self._task})


class MCPClient:
    """MCP Client for Open-LLM-Vtuber.
    Manages persistent connections to multiple MCP servers.

    One client may be used from any number of asyncio tasks.
    """

    def __init__(
        self,
        server_registery: ServerRegistry,
        send_text: Callable = None,
        client_uid: str = None,
    ) -> None:
        """Initialize the MCP Client."""
        self._connections: Dict[str, _ServerConnection] = {}
        self.active_sessions: Dict[str, ClientSession] = {}
        self._list_tools_cache: Dict[str, List[Tool]] = {}  # Cache for list_tools
        self._send_text: Callable = send_text
        self._client_uid: str = client_uid

        if isinstance(server_registery, ServerRegistry):
            self.server_registery = server_registery
        else:
            raise TypeError(
                "MCPC: Invalid server manager. Must be an instance of ServerRegistry."
            )
        logger.info("MCPC: Initialized MCPClient instance.")

    async def _ensure_server_running_and_get_session(
        self, server_name: str
    ) -> ClientSession:
        """Gets the existing session or creates a new one."""
        connection = self._connections.get(server_name)
        if connection is None:
            logger.info(f"MCPC: Starting and connecting to server '{server_name}'...")
            server = self.server_registery.get_server(server_name)
            if not server:
                raise ValueError(
                    f"MCPC: Server '{server_name}' not found in available servers."
                )
            params = StdioServerParameters(
                command=server.command,
                args=server.args,
                env=server.env,
                cwd=server.cwd,
            )
            # No await between the lookup and this insert, so concurrent
            # callers share one server process.
            connection = _ServerConnection(params, server.timeout or DEFAULT_TIMEOUT)
            self._connections[server_name] = connection

        try:
            session = await connection.wait_ready()
        except ConnectionError as e:
            logger.error(
                f"MCPC: Failed to connect to server '{server_name}': {connection.error}"
            )
            await self._discard(server_name, connection)
            raise RuntimeError(
                f"MCPC: Failed to connect to server '{server_name}'."
            ) from e

        self.active_sessions[server_name] = session
        return session

    async def _discard(self, server_name: str, connection: _ServerConnection) -> None:
        """Forget and close a connection so that the next call starts afresh."""
        if self._connections.get(server_name) is connection:
            del self._connections[server_name]
            self.active_sessions.pop(server_name, None)
        await connection.close()

    async def _discard_if_dead(self, server_name: str) -> None:
        """After a failed request, drop the server if it no longer answers."""
        connection = self._connections.get(server_name)
        if connection and not await connection.is_alive():
            logger.warning(
                f"MCPC: Server '{server_name}' stopped responding; "
                "it will be restarted on the next call."
            )
            await self._discard(server_name, connection)

    async def list_tools(self, server_name: str) -> List[Tool]:
        """List all available tools on the specified server."""
        # Check cache first
        if server_name in self._list_tools_cache:
            logger.debug(f"MCPC: Cache hit for list_tools on server '{server_name}'.")
            return self._list_tools_cache[server_name]

        logger.debug(
            f"MCPC: Cache miss for list_tools on server '{server_name}'. Fetching..."
        )
        session = await self._ensure_server_running_and_get_session(server_name)
        try:
            response = await session.list_tools()
        except Exception:
            await self._discard_if_dead(server_name)
            raise

        # Store in cache before returning
        self._list_tools_cache[server_name] = response.tools
        logger.debug(f"MCPC: Cached list_tools result for server '{server_name}'.")
        return response.tools

    async def call_tool(
        self, server_name: str, tool_name: str, tool_args: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Call a tool on the specified server.

        Returns:
            Dict containing the metadata and content_items from the tool response.
        """
        session = await self._ensure_server_running_and_get_session(server_name)
        logger.info(f"MCPC: Calling tool '{tool_name}' on server '{server_name}'...")
        try:
            response = await session.call_tool(tool_name, tool_args)
        except Exception:
            # The call is not retried: the tool may not be safe to repeat.
            await self._discard_if_dead(server_name)
            raise

        if response.isError:
            error_text = (
                response.content[0].text
                if response.content and hasattr(response.content[0], "text")
                else "Unknown server error"
            )
            logger.error(f"MCPC: Error calling tool '{tool_name}': {error_text}")
            # Return error information within the standard structure
            return {
                "metadata": getattr(response, "metadata", {}),
                "content_items": [{"type": "error", "text": error_text}],
            }

        content_items = []
        if response.content:
            for item in response.content:
                item_dict = {"type": getattr(item, "type", "text")}
                # Extract available attributes from content item
                for attr in [
                    "text",
                    "data",
                    "mimeType",
                    "url",
                    "altText",
                ]:  # Added url and altText
                    if (
                        hasattr(item, attr) and getattr(item, attr) is not None
                    ):  # Check for None
                        item_dict[attr] = getattr(item, attr)
                content_items.append(item_dict)
        else:
            logger.warning(
                f"MCPC: Tool '{tool_name}' returned no content. Returning empty content_items."
            )
            content_items.append(
                {"type": "text", "text": ""}
            )  # Ensure content_items is not empty

        result = {
            "metadata": getattr(response, "metadata", {}),
            "content_items": content_items,
        }
        return result

    async def aclose(self) -> None:
        """Closes all active server connections. Safe to call from any task."""
        connections = list(self._connections.values())
        self._connections.clear()
        self.active_sessions.clear()
        self._list_tools_cache.clear()  # Clear cache on close
        logger.info(
            f"MCPC: Closing client instance and {len(connections)} active connections..."
        )
        await asyncio.gather(*(connection.close() for connection in connections))
        logger.info("MCPC: Client instance closed.")

    async def __aenter__(self) -> "MCPClient":
        """Enter the async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        """Exit the async context manager."""
        await self.aclose()
        if exc_type:
            logger.error(f"MCPC: Exception in async context: {exc_value}")
