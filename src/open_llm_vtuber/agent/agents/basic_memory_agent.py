from contextlib import aclosing
from copy import copy
from typing import (
    AsyncIterator,
    List,
    Dict,
    Any,
    Callable,
    Literal,
    Union,
    Optional,
)
from loguru import logger
from .agent_interface import AgentInterface
from ..output_types import SentenceOutput
from ..stateless_llm.stateless_llm_interface import (
    LLMErrorMessage,
    StatelessLLMInterface,
)
from ..stateless_llm.claude_llm import AsyncLLM as ClaudeAsyncLLM
from ..stateless_llm.gemini_llm import AsyncLLM as GeminiAsyncLLM
from ..stateless_llm.openai_compatible_llm import AsyncLLM as OpenAICompatibleAsyncLLM
from ...chat_history_manager import get_history
from ..transformers import (
    sentence_divider,
    actions_extractor,
    tts_filter,
    display_processor,
)
from ...config_manager import TTSPreprocessorConfig
from ..input_types import BatchInput, TextSource
from prompts import prompt_loader
from ...mcpp.tool_manager import ToolManager
from ...mcpp.json_detector import StreamJSONDetector
from ...mcpp.types import ToolCallObject
from ...mcpp.tool_executor import ToolExecutor

# Rounds of tool execution per reply before the model has to answer without.
MAX_TOOL_ROUNDS = 8
# Safety net against unbounded growth, far beyond any realistic conversation.
MAX_MEMORY_MESSAGES = 1000

_NO_TOOL_SUPPORT = "__API_NOT_SUPPORT_TOOLS__"
_TOOL_LIMIT_ERROR = (
    "Error: Tool call limit reached. Answer with the information you already have."
)
_TOOL_LIMIT_NOTICE = "[Tool call limit reached]"
_NO_EXECUTOR_NOTICE = "[Error: ToolExecutor not configured]"
_LLM_ERROR_NOTICE = "[Error from the LLM provider. See the server logs for details.]"


class BasicMemoryAgent(AgentInterface):
    """Agent with basic chat memory and tool calling support."""

    _system: str = "You are a helpful assistant."

    def __init__(
        self,
        llm: StatelessLLMInterface,
        system: str,
        live2d_model,
        tts_preprocessor_config: TTSPreprocessorConfig = None,
        faster_first_response: bool = True,
        segment_method: str = "pysbd",
        use_mcpp: bool = False,
        interrupt_method: Literal["system", "user"] = "user",
        tool_prompts: Dict[str, str] = None,
        tool_manager: Optional[ToolManager] = None,
        tool_executor: Optional[ToolExecutor] = None,
        mcp_prompt_string: str = "",
    ):
        """Initialize agent with LLM and configuration."""
        super().__init__()
        self._memory = []
        self._live2d_model = live2d_model
        self._tts_preprocessor_config = tts_preprocessor_config
        self._faster_first_response = faster_first_response
        self._segment_method = segment_method
        self._use_mcpp = use_mcpp
        self.interrupt_method = interrupt_method
        self._tool_prompts = tool_prompts or {}
        self._interrupt_handled = False
        self.prompt_mode_flag = False
        # Assistant messages added to memory by the reply in progress.
        self._turn_replies = []
        self._group_context = None
        self._owns_llm = True

        self._mcp_prompt_string = mcp_prompt_string
        self._json_detector = StreamJSONDetector()
        self.bind_tools(tool_manager, tool_executor)

        self._set_llm(llm)
        self.set_system(system if system else self._system)

        if self._use_mcpp and not (self._tool_manager and self._tool_executor):
            logger.warning(
                "use_mcpp is True, but some MCP components are missing in the agent. Tool calling might not work as expected."
            )
        elif not self._use_mcpp and (self._tool_manager or self._tool_executor):
            logger.warning(
                "use_mcpp is False, but some MCP components were passed to the agent."
            )

        logger.info("BasicMemoryAgent initialized.")

    def _set_llm(self, llm: StatelessLLMInterface):
        """Set the LLM for chat completion."""
        self._llm = llm

    def bind_tools(
        self,
        tool_manager: Optional[ToolManager],
        tool_executor: Optional[ToolExecutor],
    ) -> None:
        """Set the tools the agent can call and the executor that runs them.

        Args:
            tool_manager: Tools available to the agent.
            tool_executor: Executor bound to an MCP client.
        """
        self._tool_manager = tool_manager
        self._tool_executor = tool_executor
        self._formatted_tools_openai = []
        self._formatted_tools_claude = []
        if tool_manager:
            self._formatted_tools_openai = tool_manager.get_formatted_tools("OpenAI")
            self._formatted_tools_claude = tool_manager.get_formatted_tools("Claude")
            logger.debug(
                f"Agent received pre-formatted tools - OpenAI: {len(self._formatted_tools_openai)}, Claude: {len(self._formatted_tools_claude)}"
            )

    def new_session(
        self,
        *,
        tool_manager: Optional[ToolManager] = None,
        tool_executor: Optional[ToolExecutor] = None,
    ) -> "BasicMemoryAgent":
        """Create an agent with its own memory for one client session.

        The LLM client is shared, and the new agent never closes it.

        Args:
            tool_manager: Tools of the session; this agent's when omitted.
            tool_executor: Executor of the session; this agent's when omitted.

        Returns:
            BasicMemoryAgent: An agent with empty memory and fresh state.
        """
        session = copy(self)
        session._memory = []
        session._turn_replies = []
        session._group_context = None
        session._interrupt_handled = False
        session.prompt_mode_flag = False
        session.last_response_failed = False
        session._json_detector = StreamJSONDetector()
        session._owns_llm = False
        session.bind_tools(
            tool_manager or self._tool_manager,
            tool_executor or self._tool_executor,
        )
        return session

    def observe_user_message(self, text: str) -> None:
        """Apply the user's reply to tool calls waiting for approval.

        Args:
            text: The message as typed or transcribed.
        """
        if self._tool_executor:
            self._tool_executor.approvals.answer(text)

    def set_system(self, system: str):
        """Set the system prompt."""
        logger.debug(f"Memory Agent: Setting system prompt: '''{system}'''")

        if self.interrupt_method == "user":
            system = f"{system}\n\nIf you received `[interrupted by user]` signal, you were interrupted."

        self._system = system

    def _add_message(self, content: str, role: str):
        """Add message to memory, skipping empty replies and exact repeats."""
        if not content and role == "assistant":
            return
        if (
            self._memory
            and self._memory[-1]["role"] == role
            and self._memory[-1]["content"] == content
        ):
            return

        message_data = {"role": role, "content": content}
        self._memory.append(message_data)
        if role == "assistant":
            self._turn_replies.append(message_data)
        self._trim_memory()

    def _trim_memory(self) -> None:
        """Drop the oldest messages once the safety cap is exceeded."""
        excess = len(self._memory) - MAX_MEMORY_MESSAGES
        if excess <= 0:
            return
        del self._memory[:excess]
        # Providers expect the conversation to open with the user.
        while self._memory and self._memory[0]["role"] != "user":
            del self._memory[0]
        logger.warning(
            f"Memory exceeded {MAX_MEMORY_MESSAGES} messages; dropped the oldest."
        )

    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        """Load memory from chat history."""
        messages = get_history(conf_uid, history_uid)

        self._memory = []
        self._turn_replies = []
        self._group_context = None
        self._interrupt_handled = False
        if self._tool_executor:
            self._tool_executor.approvals.clear()
        # "system" entries are interrupt markers: give them the same role that
        # handle_interrupt uses, or the model would think it said them.
        roles = {
            "human": "user",
            "system": "system" if self.interrupt_method == "system" else "user",
        }
        for msg in messages:
            role = roles.get(msg["role"], "assistant")
            content = msg["content"]
            if isinstance(content, str) and content:
                self._memory.append(
                    {
                        "role": role,
                        "content": content,
                    }
                )
            else:
                logger.warning(f"Skipping invalid message from history: {msg}")
        self._trim_memory()
        logger.info(f"Loaded {len(self._memory)} messages from history.")

    def handle_interrupt(self, heard_response: str) -> None:
        """Handle user interruption."""
        if self._interrupt_handled:
            return

        self._interrupt_handled = True

        # Only the reply in progress is rewritten to what the user heard. With
        # nothing heard, memory is left alone rather than erasing a reply.
        if heard_response:
            turn = {id(message) for message in self._turn_replies}
            positions = [
                index
                for index, message in enumerate(self._memory)
                if id(message) in turn
            ]
            heard = {"role": "assistant", "content": heard_response + "..."}
            if positions:
                for index in reversed(positions[1:]):
                    del self._memory[index]
                self._memory[positions[0]] = heard
            else:
                self._memory.append(heard)

        interrupt_role = "system" if self.interrupt_method == "system" else "user"
        self._memory.append(
            {
                "role": interrupt_role,
                "content": "[Interrupted by user]",
            }
        )
        logger.info(f"Handled interrupt with role '{interrupt_role}'.")

    def _to_text_prompt(self, input_data: BatchInput) -> str:
        """Format input data to text prompt."""
        message_parts = []

        for text_data in input_data.texts:
            if text_data.source == TextSource.INPUT:
                message_parts.append(text_data.content)
            elif text_data.source == TextSource.CLIPBOARD:
                message_parts.append(
                    f"[User shared content from clipboard: {text_data.content}]"
                )

        if input_data.images:
            message_parts.append("\n[User has also provided images]")

        return "\n".join(message_parts).strip()

    def _to_messages(self, input_data: BatchInput) -> List[Dict[str, Any]]:
        """Prepare messages for LLM API call."""
        messages = self._memory.copy()
        user_content = []
        text_prompt = self._to_text_prompt(input_data)
        if text_prompt:
            user_content.append({"type": "text", "text": text_prompt})

        # Sent to the model for this reply only, never stored in memory.
        note = self._tool_executor.approvals.note() if self._tool_executor else ""
        if note:
            user_content.append({"type": "text", "text": note})

        for img_data in input_data.images or []:
            if isinstance(img_data.data, str) and img_data.data.startswith(
                "data:image"
            ):
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": img_data.data, "detail": "auto"},
                    }
                )
            else:
                logger.error(
                    f"Invalid image data format: {type(img_data.data)}. Skipping image."
                )

        if user_content:
            user_message = {"role": "user", "content": user_content}
            messages.append(user_message)

            skip_memory = False
            if input_data.metadata and input_data.metadata.get("skip_memory", False):
                skip_memory = True

            if not skip_memory:
                self._add_message(text_prompt, "user")
        else:
            logger.warning("No content generated for user message.")

        return messages

    async def _run_tools(
        self,
        tool_calls: List[Any],
        caller_mode: Literal["Claude", "OpenAI", "Prompt"],
        tool_round: int,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Execute one round of tool calls, or refuse it beyond the limit.

        Args:
            tool_calls: Calls requested by the model.
            caller_mode: Result format to produce.
            tool_round: Number of this round within the current reply.

        Yields:
            Tool status updates, then one ``final_tool_results`` item.
        """
        if tool_round > MAX_TOOL_ROUNDS:
            logger.warning(f"Tool round limit of {MAX_TOOL_ROUNDS} reached.")
            results = [
                self._tool_executor.format_tool_result(
                    caller_mode,
                    call.id if isinstance(call, ToolCallObject) else call["id"],
                    _TOOL_LIMIT_ERROR,
                    True,
                )
                for call in tool_calls
            ]
            yield {"type": "final_tool_results", "results": results}
            return

        async for update in self._tool_executor.execute_tools(
            tool_calls=tool_calls,
            caller_mode=caller_mode,
        ):
            yield update

    async def _claude_tool_interaction_loop(
        self,
        initial_messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Handle Claude interaction loop with tool support."""
        messages = initial_messages.copy()
        tool_round = 0

        while True:
            turn_text = ""
            pending_tool_calls = []
            assistant_content = []

            async with aclosing(
                self._llm.chat_completion(messages, self._system, tools=tools)
            ) as stream:
                async for event in stream:
                    if event["type"] == "text_delta":
                        text = event["text"]
                        turn_text += text
                        yield text
                        if (
                            not assistant_content
                            or assistant_content[-1]["type"] != "text"
                        ):
                            assistant_content.append({"type": "text", "text": text})
                        else:
                            assistant_content[-1]["text"] += text
                    elif event["type"] == "tool_use_complete":
                        tool_call_data = event["data"]
                        logger.info(
                            f"Tool request: {tool_call_data['name']} (ID: {tool_call_data['id']})"
                        )
                        pending_tool_calls.append(tool_call_data)
                        assistant_content.append(
                            {
                                "type": "tool_use",
                                "id": tool_call_data["id"],
                                "name": tool_call_data["name"],
                                "input": tool_call_data["input"],
                            }
                        )
                    elif event["type"] == "message_stop":
                        break
                    elif event["type"] == "error":
                        logger.error(f"LLM API Error: {event['message']}")
                        self.last_response_failed = True
                        if turn_text:
                            self._add_message(turn_text, "assistant")
                        yield LLMErrorMessage(_LLM_ERROR_NOTICE)
                        return

            if turn_text.strip():
                self._add_message(turn_text, "assistant")
            if not pending_tool_calls:
                return
            if not self._tool_executor:
                logger.error(
                    "Claude Tool interaction requested but ToolExecutor is not available."
                )
                yield _NO_EXECUTOR_NOTICE
                return

            tool_round += 1
            if tool_round > MAX_TOOL_ROUNDS + 1:
                yield _TOOL_LIMIT_NOTICE
                return

            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        block
                        for block in assistant_content
                        if block["type"] != "text" or block["text"].strip()
                    ],
                }
            )
            tool_results_for_llm = []
            async for update in self._run_tools(
                pending_tool_calls, "Claude", tool_round
            ):
                if update.get("type") == "final_tool_results":
                    tool_results_for_llm = update.get("results", [])
                else:
                    yield update

            if tool_results_for_llm:
                messages.append({"role": "user", "content": tool_results_for_llm})

    async def _openai_tool_interaction_loop(
        self,
        initial_messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Handle OpenAI interaction with tool support."""
        messages = initial_messages.copy()
        tool_round = 0

        while True:
            # A model without native tool support stays in prompt mode.
            if getattr(self._llm, "support_tools", True) is False:
                self.prompt_mode_flag = True
            prompt_mode = self.prompt_mode_flag

            system_prompt = self._system
            tools_for_api = tools
            if prompt_mode:
                tools_for_api = None
                if self._mcp_prompt_string:
                    system_prompt = f"{self._system}\n\n{self._mcp_prompt_string}"
                else:
                    logger.warning("Prompt mode active but mcp_prompt_string is empty!")

            self._json_detector.reset()
            turn_text = ""
            native_calls: List[ToolCallObject] = []
            prompt_calls: List[Dict[str, Any]] = []
            switch_to_prompt_mode = False

            async with aclosing(
                self._llm.chat_completion(messages, system_prompt, tools=tools_for_api)
            ) as stream:
                async for event in stream:
                    if event == _NO_TOOL_SUPPORT:
                        switch_to_prompt_mode = not prompt_mode
                        break
                    if isinstance(event, LLMErrorMessage):
                        self.last_response_failed = True
                        yield event
                    elif isinstance(event, str):
                        turn_text += event
                        yield event
                        if not prompt_mode:
                            continue
                        detected = self._json_detector.process_chunk(event)
                        if detected and self._tool_executor:
                            prompt_calls = (
                                self._tool_executor.process_tool_from_prompt_json(
                                    detected
                                )
                            )
                            # Any other JSON is just part of the reply.
                            if prompt_calls:
                                break
                    elif isinstance(event, list) and all(
                        isinstance(call, ToolCallObject) for call in event
                    ):
                        native_calls = event
                        break

            if switch_to_prompt_mode:
                logger.warning(
                    f"LLM {getattr(self._llm, 'model', '')} has no native tool support. Switching to prompt mode."
                )
                self.prompt_mode_flag = True
                continue

            if turn_text:
                self._add_message(turn_text, "assistant")
            tool_calls = prompt_calls or native_calls
            if not tool_calls:
                return
            if not self._tool_executor:
                logger.error(
                    "OpenAI Tool interaction requested but ToolExecutor/MCPClient is not available."
                )
                yield _NO_EXECUTOR_NOTICE
                return

            tool_round += 1
            if tool_round > MAX_TOOL_ROUNDS + 1:
                yield _TOOL_LIMIT_NOTICE
                return

            if prompt_calls:
                messages.append({"role": "assistant", "content": turn_text})
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "content": turn_text if turn_text else None,
                        "tool_calls": [call.to_dict() for call in native_calls],
                    }
                )

            tool_results_for_llm = []
            async for update in self._run_tools(
                tool_calls, "Prompt" if prompt_calls else "OpenAI", tool_round
            ):
                if update.get("type") == "final_tool_results":
                    tool_results_for_llm = update.get("results", [])
                else:
                    yield update

            if not tool_results_for_llm:
                continue
            if prompt_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": "\n".join(
                            result.get("content", "Error: Malformed result")
                            for result in tool_results_for_llm
                        ),
                    }
                )
            else:
                messages.extend(tool_results_for_llm)

    def _chat_function_factory(
        self,
    ) -> Callable[[BatchInput], AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]]:
        """Create the chat pipeline function."""

        @tts_filter(self._tts_preprocessor_config)
        @display_processor()
        @actions_extractor(self._live2d_model)
        @sentence_divider(
            faster_first_response=self._faster_first_response,
            segment_method=self._segment_method,
            valid_tags=["think"],
        )
        async def chat_with_memory(
            input_data: BatchInput,
        ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
            """Process chat with memory and tools."""
            executor = self._tool_executor
            if executor:
                executor.approvals.start_turn()
            try:
                async with aclosing(respond(input_data)) as outputs:
                    async for output in outputs:
                        yield output
            finally:
                if executor:
                    executor.approvals.end_turn()

        async def respond(
            input_data: BatchInput,
        ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
            self.reset_interrupt()
            self._turn_replies = []
            self.last_response_failed = False

            messages = self._to_messages(input_data)
            tools = None
            tool_mode = None
            llm_supports_native_tools = False

            if self._use_mcpp and self._tool_manager:
                tools = None
                if isinstance(self._llm, ClaudeAsyncLLM):
                    tool_mode = "Claude"
                    tools = self._formatted_tools_claude
                    llm_supports_native_tools = True
                elif isinstance(self._llm, (OpenAICompatibleAsyncLLM, GeminiAsyncLLM)):
                    tool_mode = "OpenAI"
                    tools = self._formatted_tools_openai
                    llm_supports_native_tools = True
                else:
                    logger.warning(
                        f"LLM type {type(self._llm)} not explicitly handled for tool mode determination."
                    )

                if llm_supports_native_tools and not tools:
                    logger.warning(
                        f"No tools available/formatted for '{tool_mode}' mode, despite MCP being enabled."
                    )

            if self._use_mcpp and tool_mode == "Claude":
                logger.debug(
                    f"Starting Claude tool interaction loop with {len(tools)} tools."
                )
                async for output in self._claude_tool_interaction_loop(
                    messages, tools if tools else []
                ):
                    yield output
                return
            elif self._use_mcpp and tool_mode == "OpenAI":
                logger.debug(
                    f"Starting OpenAI tool interaction loop with {len(tools)} tools."
                )
                async for output in self._openai_tool_interaction_loop(
                    messages, tools if tools else []
                ):
                    yield output
                return
            else:
                logger.info("Starting simple chat completion.")
                complete_response = ""
                async with aclosing(
                    self._llm.chat_completion(messages, self._system)
                ) as token_stream:
                    async for event in token_stream:
                        if isinstance(event, LLMErrorMessage):
                            self.last_response_failed = True
                            yield event
                            continue
                        text_chunk = ""
                        if (
                            isinstance(event, dict)
                            and event.get("type") == "text_delta"
                        ):
                            text_chunk = event.get("text", "")
                        elif isinstance(event, str):
                            text_chunk = event
                        if text_chunk:
                            yield text_chunk
                            complete_response += text_chunk
                if complete_response:
                    self._add_message(complete_response, "assistant")

        return chat_with_memory

    async def chat(
        self,
        input_data: BatchInput,
    ) -> AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]:
        """Run chat pipeline."""
        chat_func_decorated = self._chat_function_factory()
        async for output in chat_func_decorated(input_data):
            yield output

    async def close(self) -> None:
        """Close resources owned by the underlying stateless LLM when supported."""
        if not self._owns_llm:
            return
        close = getattr(self._llm, "close", None) or getattr(self._llm, "aclose", None)
        if close is not None:
            await close()

    def reset_interrupt(self) -> None:
        """Reset interrupt flag."""
        self._interrupt_handled = False

    def start_group_conversation(
        self, human_name: str, ai_participants: List[str]
    ) -> None:
        """Start a group conversation."""
        if not self._tool_prompts:
            logger.warning("Tool prompts dictionary is not set.")
            return

        other_ais = ", ".join(name for name in ai_participants)
        prompt_name = self._tool_prompts.get("group_conversation_prompt", "")

        if not prompt_name:
            logger.warning("No group conversation prompt name found.")
            return

        try:
            group_context = prompt_loader.load_util(prompt_name).format(
                human_name=human_name, other_ais=other_ais
            )
            # Replace the prompt of an earlier group chat instead of stacking.
            self._memory = [
                message
                for message in self._memory
                if message is not self._group_context
            ]
            self._group_context = {"role": "user", "content": group_context}
            self._memory.append(self._group_context)
        except FileNotFoundError:
            logger.error(f"Group conversation prompt file not found: {prompt_name}")
        except KeyError as e:
            logger.error(f"Missing formatting key in group conversation prompt: {e}")
        except Exception as e:
            logger.error(f"Failed to load group conversation prompt: {e}")
