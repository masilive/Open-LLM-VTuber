from typing import Dict, List, Optional, Tuple
import asyncio
from loguru import logger
from collections import defaultdict


class MessageHandler:
    def __init__(self):
        self._response_events: Dict[
            str, Dict[Tuple[str, Optional[str]], List[asyncio.Event]]
        ] = defaultdict(dict)
        self._response_data: Dict[str, Dict[Tuple[str, Optional[str]], dict]] = (
            defaultdict(dict)
        )

    async def wait_for_response(
        self,
        client_uid: str,
        response_type: str,
        request_id: str | None = None,
        timeout: float | None = None,
    ) -> Optional[dict]:
        """
        Wait for a response of specific type and optional request_id from a client.

        Several callers may wait for the same response; all of them receive it.

        Args:
            client_uid: Client identifier
            response_type: Type of response to wait for
            request_id: Optional identifier for the specific request
            timeout: Optional timeout in seconds. If None, wait indefinitely

        Returns:
            Optional[dict]: Response data if received, None if timeout
        """
        event = asyncio.Event()
        response_key = (response_type, request_id)
        self._response_events[client_uid].setdefault(response_key, []).append(event)

        try:
            if timeout is not None:
                # Wait with timeout
                await asyncio.wait_for(event.wait(), timeout)
            else:
                # Wait indefinitely
                await event.wait()

            return self._response_data.get(client_uid, {}).get(response_key)
        except asyncio.TimeoutError:
            logger.warning(
                f"Timeout waiting for {response_type} (ID: {request_id}) from {client_uid}"
            )
            return None
        finally:
            self._forget_waiter(client_uid, response_key, event)

    def _forget_waiter(
        self,
        client_uid: str,
        response_key: Tuple[str, Optional[str]],
        event: asyncio.Event,
    ) -> None:
        # ``get`` so that a cleaned-up client is not re-created.
        waiting = self._response_events.get(client_uid, {})
        events = waiting.get(response_key, [])
        if event in events:
            events.remove(event)
        if not events:
            waiting.pop(response_key, None)
            self._response_data.get(client_uid, {}).pop(response_key, None)
        if not waiting:
            self._response_events.pop(client_uid, None)
            self._response_data.pop(client_uid, None)

    def handle_message(self, client_uid: str, message: dict) -> None:
        """
        Process an incoming message, potentially matching a response event waiting.

        Args:
            client_uid: Client identifier
            message: Message data dictionary, expected to contain 'type' and optionally 'request_id'
        """
        msg_type = message.get("type")
        request_id = message.get("request_id")
        if not isinstance(msg_type, str) or not msg_type:
            return
        if request_id is not None and not isinstance(request_id, str):
            return

        response_key = (msg_type, request_id)
        events = self._response_events.get(client_uid, {}).get(response_key)
        if events:
            self._response_data[client_uid][response_key] = message
            for event in events:
                event.set()

    def cleanup_client(self, client_uid: str) -> None:
        """
        Cleanup all events and cached data for a given client.

        Args:
            client_uid: Client identifier
        """
        for events in self._response_events.pop(client_uid, {}).values():
            for event in events:
                event.set()
        self._response_data.pop(client_uid, None)


message_handler = MessageHandler()
