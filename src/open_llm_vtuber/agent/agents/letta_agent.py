import asyncio
from contextlib import suppress
from typing import AsyncIterator, List, Dict, Any
from .agent_interface import AgentInterface
from ..output_types import SentenceOutput
from ..transformers import (
    sentence_divider,
    actions_extractor,
    tts_filter,
    display_processor,
)
from ...config_manager import TTSPreprocessorConfig
from ..input_types import BatchInput, TextSource
from letta_client import Letta


class LettaAgent(AgentInterface):
    """
    Custom Letta class to interface with the Letta server.

    The conversation lives on the Letta server under the configured agent ID, so
    there is nothing to separate per client: ``new_session`` returns this agent,
    and all sessions talk to the same server-side memory.
    """

    def __init__(
        self,
        live2d_model,
        id,
        tts_preprocessor_config: TTSPreprocessorConfig = None,
        faster_first_response: bool = True,
        segment_method: str = "pysbd",
        host: str = "localhost",
        port: int = 8283,
    ):
        super().__init__()
        self.url = f"http://{host}:{port}"
        self.client = Letta(base_url=self.url)
        self.id = id
        # Initialize decorator parameters
        self._tts_preprocessor_config = tts_preprocessor_config
        self._live2d_model = live2d_model
        self._faster_first_response = faster_first_response
        self._segment_method = segment_method

        # Delay decorator application
        self.chat = tts_filter(self._tts_preprocessor_config)(
            display_processor()(
                actions_extractor(self._live2d_model)(
                    sentence_divider(
                        faster_first_response=self._faster_first_response,
                        segment_method=self._segment_method,
                        valid_tags=["think"],
                    )(self.chat)
                )
            )
        )

    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        # The Letta Server automatically stores historical messages, so this part is not needed
        pass

    def handle_interrupt(self, heard_response: str) -> None:
        pass

    async def generator_to_async(self, gen):
        """Iterate a blocking stream without blocking the event loop."""
        iterator = iter(gen)
        end = object()
        try:
            while True:
                item = await asyncio.to_thread(next, iterator, end)
                if item is end:
                    break
                yield item
        finally:
            close = getattr(gen, "close", None)
            if close:
                # After a cancellation the reading thread may still be busy.
                with suppress(ValueError):
                    close()

    async def chat(self, input_data: BatchInput) -> AsyncIterator[SentenceOutput]:
        messages = self._to_messages(input_data)
        messages_api = self.client.agents.messages
        # Renamed from create_stream() to stream() in letta-client 1.x.
        create_stream = getattr(messages_api, "create_stream", None) or (
            messages_api.stream
        )
        stream = self.generator_to_async(
            await asyncio.to_thread(
                create_stream,
                agent_id=self.id,
                messages=messages,
                stream_tokens=True,
            )
        )

        async for token in stream:
            # Reasoning, tool and ping events are not part of the reply.
            if token.message_type != "assistant_message":
                continue
            content = token.content
            if not isinstance(content, str):
                content = "".join(getattr(part, "text", "") for part in content)
            yield content

    def _to_text_prompt(self, input_data: BatchInput) -> str:
        """
        Format BatchInput into a prompt string for the LLM.

        Args:
            input_data: BatchInput - The input data containing texts

        Returns:
            str - Formatted message string
        """
        message_parts = []

        # Process text inputs in order
        for text_data in input_data.texts:
            if text_data.source == TextSource.INPUT:
                message_parts.append(text_data.content)
            elif text_data.source == TextSource.CLIPBOARD:
                message_parts.append(f"[Clipboard content: {text_data.content}]")

        return "\n".join(message_parts)

    def _to_messages(self, input_data: BatchInput) -> List[Dict[str, Any]]:
        """
        Prepare messages list without image support.
        """
        messages = []

        if input_data.images:
            content = []
            text_content = self._to_text_prompt(input_data)
            content.append({"type": "text", "text": text_content})
            user_message = {"role": "user", "content": content}
        else:
            user_message = {"role": "user", "content": self._to_text_prompt(input_data)}

        messages.append(user_message)

        return messages
