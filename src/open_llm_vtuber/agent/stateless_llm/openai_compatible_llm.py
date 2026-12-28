"""Description: This file contains the implementation of the `AsyncLLM` class.
This class is responsible for handling asynchronous interaction with OpenAI API compatible
endpoints for language generation.
"""

from typing import AsyncIterator, List, Dict, Any
from uuid import uuid4

from openai import (
    AsyncStream,
    AsyncOpenAI,
    APIError,
    APIConnectionError,
    RateLimitError,
    NotGiven,
    NOT_GIVEN,
)
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall
from loguru import logger

from .stateless_llm_interface import LLMErrorMessage, StatelessLLMInterface
from ...mcpp.types import ToolCallObject


class AsyncLLM(StatelessLLMInterface):
    def __init__(
        self,
        model: str,
        base_url: str,
        llm_api_key: str = "z",
        organization_id: str = "z",
        project_id: str = "z",
        temperature: float = 1.0,
    ):
        """
        Initializes an instance of the `AsyncLLM` class.

        Parameters:
        - model (str): The model to be used for language generation.
        - base_url (str): The base URL for the OpenAI API.
        - organization_id (str, optional): The organization ID for the OpenAI API. Defaults to "z".
        - project_id (str, optional): The project ID for the OpenAI API. Defaults to "z".
        - llm_api_key (str, optional): The API key for the OpenAI API. Defaults to "z".
        - temperature (float, optional): What sampling temperature to use, between 0 and 2. Defaults to 1.0.
        """
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.client = AsyncOpenAI(
            base_url=base_url,
            organization=organization_id,
            project=project_id,
            api_key=llm_api_key,
        )
        self.support_tools = True

        logger.info(
            f"Initialized AsyncLLM with the parameters: {self.base_url}, {self.model}"
        )

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        system: str = None,
        tools: List[Dict[str, Any]] | NotGiven = NOT_GIVEN,
    ) -> AsyncIterator[str | List[ChoiceDeltaToolCall]]:
        """
        Generates a chat completion using the OpenAI API asynchronously.

        Parameters:
        - messages (List[Dict[str, Any]]): The list of messages to send to the API.
        - system (str, optional): System prompt to use for this completion.
        - tools (List[Dict[str, str]], optional): List of tools to use for this completion.

        Yields:
        - str: The content of each chunk from the API response.
        - List[ChoiceDeltaToolCall]: The tool calls detected in the response.

        Raises:
        - APIConnectionError: When the server cannot be reached
        - RateLimitError: When a 429 status code is received
        - APIError: For other API-related errors
        """
        stream = None
        # Tool call related state variables
        accumulated_tool_calls = {}
        in_tool_call = False

        try:
            # If system prompt is provided, add it to the messages
            messages_with_system = messages
            if system:
                messages_with_system = [
                    {"role": "system", "content": system},
                    *messages,
                ]
            logger.debug(f"Sending {len(messages_with_system)} messages")

            # The API rejects an empty tool list, so send none at all.
            available_tools = (tools or NOT_GIVEN) if self.support_tools else NOT_GIVEN

            stream: AsyncStream[
                ChatCompletionChunk
            ] = await self.client.chat.completions.create(
                messages=messages_with_system,
                model=self.model,
                stream=True,
                temperature=self.temperature,
                tools=available_tools,
            )
            logger.debug(
                f"Tool Support: {self.support_tools}, Available tools: {available_tools}"
            )

            async for chunk in stream:
                # Guard against chunks with missing choices field (e.g., from OpenWebUI)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                if self.support_tools:
                    tool_calls = getattr(delta, "tool_calls", None)
                    if tool_calls:
                        logger.debug(f"Tool calls detected in chunk: {tool_calls}")
                        in_tool_call = True
                        for tool_call in tool_calls:
                            self._accumulate_tool_call(
                                accumulated_tool_calls, tool_call
                            )
                        continue

                    # If we were in a tool call but now we're not, yield the tool call result
                    if in_tool_call:
                        in_tool_call = False
                        yield self._complete_tool_calls(accumulated_tool_calls)
                        accumulated_tool_calls = {}  # Reset for potential future tool calls

                # Process regular content chunks
                if delta.content is None:
                    delta.content = ""
                yield delta.content

            # If stream ends while still in a tool call, make sure to yield the tool call
            if in_tool_call:
                yield self._complete_tool_calls(accumulated_tool_calls)

        except APIConnectionError as e:
            logger.error(
                f"Error calling the chat endpoint: Connection error. Failed to connect to the LLM API. \nCheck the configurations and the reachability of the LLM backend. \nSee the logs for details. \nTroubleshooting with documentation: https://open-llm-vtuber.github.io/docs/faq#%E9%81%87%E5%88%B0-error-calling-the-chat-endpoint-%E9%94%99%E8%AF%AF%E6%80%8E%E4%B9%88%E5%8A%9E \n{e.__cause__}"
            )
            yield LLMErrorMessage(
                "Error calling the chat endpoint: Connection error. Failed to connect to the LLM API. Check the configurations and the reachability of the LLM backend. See the logs for details. Troubleshooting with documentation: [https://open-llm-vtuber.github.io/docs/faq#%E9%81%87%E5%88%B0-error-calling-the-chat-endpoint-%E9%94%99%E8%AF%AF%E6%80%8E%E4%B9%88%E5%8A%9E]"
            )

        except RateLimitError as e:
            logger.error(
                f"Error calling the chat endpoint: Rate limit exceeded: {e.response}"
            )
            yield LLMErrorMessage(
                "Error calling the chat endpoint: Rate limit exceeded. Please try again later. See the logs for details."
            )

        except APIError as e:
            if "does not support tools" in str(e):
                self.support_tools = False
                logger.warning(
                    f"{self.model} does not support tools. Disabling tool support."
                )
                yield "__API_NOT_SUPPORT_TOOLS__"
                return
            logger.error(f"LLM API: Error occurred: {e}")
            logger.info(f"Base URL: {self.base_url}")
            logger.info(f"Model: {self.model}")
            logger.info(f"temperature: {self.temperature}")
            yield LLMErrorMessage(
                "Error calling the chat endpoint: Error occurred while generating response. See the logs for details."
            )

        finally:
            # make sure the stream is properly closed
            # so when interrupted, no more tokens will being generated.
            if stream:
                logger.debug("Chat completion finished.")
                await stream.close()
                logger.debug("Stream closed.")

    @staticmethod
    def _accumulate_tool_call(
        accumulated: Dict[int, Dict[str, Any]], tool_call: ChoiceDeltaToolCall
    ) -> None:
        """Merge one streamed tool-call fragment into the calls collected so far.

        Args:
            accumulated: Tool calls collected so far, keyed by their index.
            tool_call: Fragment from the current chunk.
        """
        entry = accumulated.setdefault(
            tool_call.index,
            {
                "index": tool_call.index,
                "id": None,
                "type": None,
                "function": {"name": "", "arguments": ""},
            },
        )
        if tool_call.id:
            entry["id"] = tool_call.id
        if tool_call.type:
            entry["type"] = tool_call.type
        function = tool_call.function
        if function:
            if function.name:
                entry["function"]["name"] = function.name
            if function.arguments:
                entry["function"]["arguments"] += function.arguments

    @staticmethod
    def _complete_tool_calls(
        accumulated: Dict[int, Dict[str, Any]],
    ) -> List[ToolCallObject]:
        """Turn the collected fragments into tool-call objects.

        Args:
            accumulated: Tool calls keyed by their index.

        Returns:
            The complete tool calls. Providers that send no ID get a generated
            one, because the result has to refer back to it.
        """
        logger.info(f"Complete tool calls: {accumulated}")
        for entry in accumulated.values():
            entry["id"] = entry["id"] or f"call_{uuid4().hex}"
        return [ToolCallObject.from_dict(entry) for entry in accumulated.values()]
