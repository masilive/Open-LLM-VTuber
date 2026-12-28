"""Description: This file contains the implementation of the LLM class using llama.cpp.
This class provides a stateless interface to llama.cpp for language generation.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator, List, Dict, Any
from llama_cpp import Llama
from loguru import logger

from .stateless_llm_interface import StatelessLLMInterface

_STREAM_END = object()


class LLM(StatelessLLMInterface):
    def __init__(
        self,
        model_path: str,
        **kwargs,
    ):
        """
        Initializes a stateless instance of the LLM class using llama.cpp.

        Parameters:
        - model_path (str): Path to the GGUF model file
        - **kwargs: Additional arguments passed to Llama constructor
        """
        logger.info(f"Initializing llama cpp with model path: {model_path}")
        self.model_path = model_path
        try:
            self.llm = Llama(model_path=model_path, **kwargs)
        except Exception as e:
            logger.critical(f"Failed to initialize Llama model: {e}")
            raise
        # A Llama instance is not thread safe: it gets one worker thread, and one
        # generation at a time even when several sessions share it.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama")
        self._generation_lock = asyncio.Lock()

    async def chat_completion(
        self, messages: List[Dict[str, Any]], system: str = None
    ) -> AsyncIterator[str]:
        """
        Generates a chat completion using llama.cpp asynchronously.

        Parameters:
        - messages (List[Dict[str, Any]]): The list of messages to send to the model.
        - system (str, optional): System prompt to use for this completion.

        Yields:
        - str: The content of each chunk from the model response.
        """
        logger.debug(f"Generating completion for {len(messages)} messages")

        try:
            # Add system prompt if provided
            messages_with_system = messages
            if system:
                messages_with_system = [
                    {"role": "system", "content": system},
                    *messages,
                ]

            loop = asyncio.get_running_loop()
            async with self._generation_lock:
                chat_completion = await loop.run_in_executor(
                    self._worker,
                    lambda: self.llm.create_chat_completion(
                        messages=messages_with_system,
                        stream=True,
                    ),
                )

                # Each token is computed inside next(), so it runs off the loop.
                while True:
                    chunk = await loop.run_in_executor(
                        self._worker, next, chat_completion, _STREAM_END
                    )
                    if chunk is _STREAM_END:
                        break
                    if chunk.get("choices") and chunk["choices"][0].get("delta"):
                        content = chunk["choices"][0]["delta"].get("content", "")
                        if content:
                            yield content

        except Exception as e:
            logger.error(f"Error in chat completion: {e}")
            raise
