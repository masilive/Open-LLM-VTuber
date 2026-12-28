"""Native Google Gemini streaming LLM implementation."""

import base64
import binascii
import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from loguru import logger

from ...mcpp.types import ToolCallFunctionObject, ToolCallObject
from .stateless_llm_interface import LLMErrorMessage, StatelessLLMInterface

_DATA_URL_PATTERN = re.compile(
    r"^data:(?P<mime_type>[^;,]+);base64,(?P<data>.+)$", re.DOTALL
)
_DEFAULT_MODEL = "gemini-3.5-flash-lite"
_DEFAULT_FALLBACK_MODELS = ("gemini-3.1-flash-lite",)
_FALLBACK_ELIGIBLE_STATUS_CODES = {404, 408, 409, 429, 500, 502, 503, 504}
_RETRY_IN_DURATION_PATTERN = re.compile(
    r"retry in (?:(?P<hours>\d+(?:\.\d+)?)h)?(?:(?P<minutes>\d+(?:\.\d+)?)m)?(?P<seconds>\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)
_RETRY_DELAY_JSON_PATTERN = re.compile(
    r"[\"']retryDelay[\"']\s*:\s*[\"'](?P<seconds>\d+(?:\.\d+)?)s[\"']",
    re.IGNORECASE,
)


class AsyncLLM(StatelessLLMInterface):
    """Stateless streaming Gemini client using the native google-genai SDK."""

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        llm_api_key: str | None = None,
        temperature: float = 1.0,
        thinking_level: str = "medium",
        fallback_models: list[str] | None = None,
    ) -> None:
        """Initialize a native Gemini streaming client.

        Args:
            model: Gemini model identifier.
            llm_api_key: Gemini Developer API key. If omitted, the SDK can use its
                own supported environment configuration.
            temperature: Sampling temperature.
            thinking_level: Reasoning depth: minimal, low, medium, or high.
            fallback_models: Gemini models to try when the primary model fails
                before producing content. Pass an empty list to disable fallback.
        """
        self.model = model
        self.temperature = temperature
        self.thinking_level = self._parse_thinking_level(thinking_level)
        self.fallback_models = (
            list(_DEFAULT_FALLBACK_MODELS)
            if fallback_models is None
            else list(fallback_models)
        )
        self._model_retry_after: dict[str, float] = {}
        self.client = genai.Client(
            api_key=llm_api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )

        logger.info(
            "Initialized native Gemini LLM with model {} and thinking level {}",
            self.model,
            self.thinking_level.value,
        )

    @staticmethod
    def _parse_thinking_level(thinking_level: str) -> types.ThinkingLevel:
        """Parse a user-facing thinking level into the SDK enum."""
        normalized = str(thinking_level or "medium").strip().upper()
        try:
            return types.ThinkingLevel[normalized]
        except KeyError as exc:
            valid_levels = ", ".join(
                level.name.lower()
                for level in types.ThinkingLevel
                if level != types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED
            )
            raise ValueError(
                f"Unsupported Gemini thinking level '{thinking_level}'. "
                f"Expected one of: {valid_levels}."
            ) from exc

    @staticmethod
    def _flatten_text_content(content: Any) -> str:
        """Flatten OpenAI-style text content into plain text."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_items = []
            for item in content:
                if isinstance(item, str):
                    text_items.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_items.append(str(item.get("text", "")))
            return "\n".join(item for item in text_items if item)
        return str(content)

    @staticmethod
    def _part_from_data_url(data_url: str) -> types.Part | None:
        """Convert a base64 data URL into a Gemini inline-data part."""
        match = _DATA_URL_PATTERN.match(data_url)
        if not match:
            logger.warning(
                "Unsupported Gemini image input format; expected a base64 data URL."
            )
            return None
        try:
            image_bytes = base64.b64decode(match.group("data"), validate=True)
        except (binascii.Error, ValueError) as exc:
            logger.warning(f"Skipping invalid base64 Gemini image input: {exc}")
            return None
        return types.Part.from_bytes(
            data=image_bytes,
            mime_type=match.group("mime_type"),
        )

    def _parts_from_content(self, content: Any) -> list[types.Part]:
        """Convert OpenAI-style message content into Gemini content parts."""
        parts: list[types.Part] = []
        if isinstance(content, str):
            if content:
                parts.append(types.Part.from_text(text=content))
            return parts
        if not isinstance(content, list):
            text = self._flatten_text_content(content)
            if text:
                parts.append(types.Part.from_text(text=text))
            return parts

        for item in content:
            if isinstance(item, str):
                if item:
                    parts.append(types.Part.from_text(text=item))
                continue
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                text = str(item.get("text", ""))
                if text:
                    parts.append(types.Part.from_text(text=text))
            elif item_type == "image_url":
                image_url = item.get("image_url") or {}
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if isinstance(url, str):
                    image_part = self._part_from_data_url(url)
                    if image_part is not None:
                        parts.append(image_part)
        return parts

    @staticmethod
    def _parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
        """Parse OpenAI-style function arguments into a dictionary."""
        if isinstance(raw_arguments, dict):
            return raw_arguments
        try:
            parsed = json.loads(raw_arguments or "{}")
        except (TypeError, json.JSONDecodeError):
            logger.warning(
                "Invalid tool-call arguments in conversation history; using empty arguments."
            )
            return {}
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}

    @staticmethod
    def _tool_names_by_id(messages: list[dict[str, Any]]) -> dict[str, str]:
        """Build a tool-call ID to function-name lookup from OpenAI-style history."""
        names_by_id: dict[str, str] = {}
        for message in messages:
            for tool_call in message.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function") or {}
                tool_call_id = tool_call.get("id")
                function_name = function.get("name")
                if tool_call_id and function_name:
                    names_by_id[str(tool_call_id)] = str(function_name)
        return names_by_id

    def _convert_messages(
        self,
        messages: list[dict[str, Any]],
        system: str | None,
    ) -> tuple[list[types.Content], str | None]:
        """Convert OpenAI-style conversation messages into Gemini contents."""
        system_parts = [system] if system else []
        contents: list[types.Content] = []
        tool_names_by_id = self._tool_names_by_id(messages)

        for message in messages:
            role = message.get("role")
            content = message.get("content")

            if role == "system":
                system_text = self._flatten_text_content(content)
                if system_text:
                    system_parts.append(system_text)
                continue

            if role == "assistant":
                parts = self._parts_from_content(content)
                for tool_call in message.get("tool_calls") or []:
                    if not isinstance(tool_call, dict):
                        continue
                    function = tool_call.get("function") or {}
                    function_name = function.get("name")
                    if not function_name:
                        continue
                    provider_data = tool_call.get("provider_data")
                    if not isinstance(provider_data, dict):
                        provider_data = {}
                    thought_signature = provider_data.get("thought_signature")
                    if thought_signature is not None and not isinstance(
                        thought_signature, bytes
                    ):
                        logger.warning(
                            "Dropping malformed Gemini thought signature of type {}.",
                            type(thought_signature).__name__,
                        )
                        thought_signature = None
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                name=str(function_name),
                                args=self._parse_tool_arguments(
                                    function.get("arguments")
                                ),
                            ),
                            thought_signature=thought_signature,
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
                continue

            if role == "tool":
                tool_call_id = str(message.get("tool_call_id") or "")
                function_name = tool_names_by_id.get(
                    tool_call_id, tool_call_id or "tool_result"
                )
                result_text = self._flatten_text_content(content)
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=function_name,
                                response={"result": result_text},
                            )
                        ],
                    )
                )
                continue

            if role == "user":
                parts = self._parts_from_content(content)
                if parts:
                    contents.append(types.Content(role="user", parts=parts))
                continue

            logger.warning(f"Skipping unsupported Gemini message role: {role}")

        system_instruction = "\n\n".join(part for part in system_parts if part)
        return contents, system_instruction or None

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]] | None) -> list[types.Tool] | None:
        """Convert OpenAI-style function tools into Gemini function declarations."""
        declarations: list[types.FunctionDeclaration] = []
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function") or {}
            name = function.get("name")
            if not name:
                continue
            declarations.append(
                types.FunctionDeclaration(
                    name=str(name),
                    description=str(function.get("description") or ""),
                    parameters_json_schema=function.get("parameters")
                    or {"type": "object", "properties": {}},
                )
            )
        if not declarations:
            return None
        return [types.Tool(function_declarations=declarations)]

    @staticmethod
    def _convert_function_call(
        function_call: types.FunctionCall,
        index: int,
        thought_signature: bytes | None = None,
        first_call_index: int = 0,
    ) -> ToolCallObject:
        """Convert a Gemini function call into the project's OpenAI-style type."""
        arguments = function_call.args or {}
        provider_data = {}
        if thought_signature:
            provider_data["thought_signature"] = thought_signature
        return ToolCallObject(
            id=function_call.id or f"gemini-function-call-{first_call_index + index}",
            type="function",
            index=index,
            function=ToolCallFunctionObject(
                name=function_call.name or "",
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
            provider_data=provider_data,
        )

    def _candidate_models(self) -> list[str]:
        """Return currently usable primary and fallback models without duplicates."""
        candidates: list[str] = []
        now = time.monotonic()
        for model in [self.model, *self.fallback_models]:
            normalized = str(model or "").strip()
            if not normalized or normalized in candidates:
                continue
            retry_after = self._model_retry_after.get(normalized, 0)
            if retry_after <= now:
                self._model_retry_after.pop(normalized, None)
                candidates.append(normalized)
            else:
                logger.debug(
                    "Skipping Gemini model {} for {:.1f} seconds after a recent provider failure.",
                    normalized,
                    retry_after - now,
                )
        return candidates

    @staticmethod
    def _should_fallback(exc: genai_errors.APIError) -> bool:
        """Return whether an API failure is appropriate for model fallback."""
        return exc.code in _FALLBACK_ELIGIBLE_STATUS_CODES

    @staticmethod
    def _parse_retry_delay(exc: genai_errors.APIError) -> float | None:
        """Parse the provider-supplied retry delay from a Gemini API error."""
        error_text = str(exc)
        json_delay = _RETRY_DELAY_JSON_PATTERN.search(error_text)
        if json_delay:
            return float(json_delay.group("seconds"))

        duration = _RETRY_IN_DURATION_PATTERN.search(error_text)
        if not duration:
            return None
        hours = float(duration.group("hours") or 0)
        minutes = float(duration.group("minutes") or 0)
        seconds = float(duration.group("seconds") or 0)
        return hours * 3600 + minutes * 60 + seconds

    @classmethod
    def _fallback_cooldown_seconds(cls, exc: genai_errors.APIError) -> float:
        """Return how long a failed model should be skipped before retrying."""
        if exc.code == 404:
            return 24 * 60 * 60
        if exc.code == 429:
            return min(cls._parse_retry_delay(exc) or 5 * 60, 24 * 60 * 60)
        if exc.code in {500, 502, 503, 504}:
            return 60
        return 30

    def _mark_model_failed(self, model: str, exc: genai_errors.APIError) -> None:
        """Temporarily skip a model after a fallback-eligible provider failure."""
        cooldown = self._fallback_cooldown_seconds(exc)
        self._model_retry_after[model] = time.monotonic() + cooldown

    async def _stream_completion(
        self,
        model: str,
        contents: list[types.Content],
        generation_config: types.GenerateContentConfig,
        first_call_index: int = 0,
    ) -> AsyncIterator[str | list[ToolCallObject]]:
        """Stream one completion attempt for a specific Gemini model.

        Args:
            model: Gemini model identifier for this attempt.
            contents: Gemini-native conversation contents.
            generation_config: Gemini generation configuration.
            first_call_index: Number of tool calls already in the history, so
                that generated tool-call IDs stay unique across tool rounds.

        Yields:
            Incremental text chunks followed by complete tool calls when present.
        """
        stream = None
        try:
            stream = await self.client.aio.models.generate_content_stream(
                model=model,
                contents=contents,
                config=generation_config,
            )

            function_calls: list[tuple[types.FunctionCall, bytes | None]] = []
            pending_signature: bytes | None = None
            async for chunk in stream:
                text_parts: list[str] = []
                for candidate in chunk.candidates or []:
                    content = candidate.content
                    if not content:
                        continue
                    for part in content.parts or []:
                        if part.thought_signature:
                            pending_signature = part.thought_signature
                        if part.text:
                            text_parts.append(part.text)
                        if part.function_call:
                            signature = part.thought_signature
                            if signature is None and not function_calls:
                                signature = pending_signature
                            function_calls.append((part.function_call, signature))
                if text_parts:
                    yield "".join(text_parts)

            if function_calls:
                yield [
                    self._convert_function_call(
                        function_call,
                        index,
                        thought_signature=thought_signature,
                        first_call_index=first_call_index,
                    )
                    for index, (function_call, thought_signature) in enumerate(
                        function_calls
                    )
                ]
        finally:
            if stream is not None:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()

    async def close(self) -> None:
        """Close asynchronous network resources owned by the Gemini client."""
        aclose = getattr(self.client.aio, "aclose", None)
        if aclose is not None:
            await aclose()

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str | list[ToolCallObject]]:
        """Generate a streaming Gemini chat completion.

        Args:
            messages: OpenAI-style conversation messages.
            system: System prompt for this completion.
            tools: OpenAI-style function tool definitions.

        Yields:
            Incremental text chunks followed by a list of complete tool calls when
            Gemini requests function execution.
        """
        try:
            contents, system_instruction = self._convert_messages(messages, system)
            generation_config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self.temperature,
                thinking_config=types.ThinkingConfig(
                    include_thoughts=False,
                    thinking_level=self.thinking_level,
                ),
                tools=self._convert_tools(tools),
            )
        except Exception as exc:
            logger.exception(f"Unexpected Gemini request preparation error: {exc}")
            yield LLMErrorMessage(
                "Error calling the Gemini endpoint: Unexpected error while generating response. See the logs for details."
            )
            return

        previous_calls = sum(len(m.get("tool_calls") or []) for m in messages)

        candidate_models = self._candidate_models()
        if not candidate_models:
            logger.warning(
                "All configured Gemini models are temporarily skipped after recent provider failures."
            )

        for model_index, model in enumerate(candidate_models):
            emitted_content = False
            try:
                async for event in self._stream_completion(
                    model, contents, generation_config, previous_calls
                ):
                    emitted_content = True
                    yield event
                if model_index:
                    logger.warning(
                        "Gemini fallback model {} generated the response after earlier model failure.",
                        model,
                    )
                return
            except genai_errors.APIError as exc:
                if emitted_content:
                    logger.error(
                        "Gemini model {} failed after partial content was emitted: {}",
                        model,
                        exc,
                    )
                    break

                if self._should_fallback(exc):
                    self._mark_model_failed(model, exc)

                next_model = (
                    candidate_models[model_index + 1]
                    if model_index + 1 < len(candidate_models)
                    else None
                )
                if next_model and self._should_fallback(exc):
                    logger.warning(
                        "Gemini model {} failed before generating content with status {}: {}. Falling back to {}.",
                        model,
                        exc.code,
                        exc,
                        next_model,
                    )
                    continue

                logger.error(
                    "Gemini API error while generating a response with model {}: {}",
                    model,
                    exc,
                )
                break
            except Exception as exc:
                logger.exception(
                    "Unexpected Gemini error while generating a response with model {}: {}",
                    model,
                    exc,
                )
                yield LLMErrorMessage(
                    "Error calling the Gemini endpoint: Unexpected error while generating response. See the logs for details."
                )
                return

        yield LLMErrorMessage(
            "Error calling the Gemini endpoint: Error occurred while generating response. See the logs for details."
        )
