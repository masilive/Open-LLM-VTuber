from abc import ABC, abstractmethod
from typing import AsyncIterator
from loguru import logger

from ..output_types import BaseOutput
from ..input_types import BaseInput


class AgentInterface(ABC):
    """Base interface for all agent implementations"""

    # True when the latest reply contains a provider error message, which should
    # not be saved to the chat history as something the AI said.
    last_response_failed: bool = False

    def new_session(self, *, tool_manager=None, tool_executor=None) -> "AgentInterface":
        """Return the agent to use for one client session.

        Agents that hold conversation state return a separate instance that
        shares the model client but nothing about the conversation. The default
        returns this agent, for agents that keep no state in this process.

        Args:
            tool_manager: Tools available to this session.
            tool_executor: Executor bound to this session's MCP client.

        Returns:
            AgentInterface: The session's agent.
        """
        return self

    def observe_user_message(self, text: str) -> None:
        """
        Hear what the human said, before the reply to it is generated.

        Only words the human typed or spoke are passed here, never text from
        other AI characters, so it can be trusted to approve tool calls.

        Args:
            text: The message as typed or transcribed.
        """

    def bind_tools(self, tool_manager, tool_executor) -> None:
        """Replace the tools of an agent that supports tool calling.

        Args:
            tool_manager: Tools available to the agent.
            tool_executor: Executor that runs them.
        """

    @abstractmethod
    async def chat(self, input_data: BaseInput) -> AsyncIterator[BaseOutput]:
        """
        Chat with the agent asynchronously.

        This function should be implemented by the agent.
        Output type depends on the agent's output_type:
        - SentenceOutput: For text-based responses with display and TTS text
        - AudioOutput: For direct audio output with display text and transcript

        Args:
            input_data: BaseInput - User input data

        Returns:
            AsyncIterator[BaseOutput] - Stream of agent outputs
        """
        logger.critical("Agent: No chat function set.")
        raise ValueError("Agent: No chat function set.")

    @abstractmethod
    def handle_interrupt(self, heard_response: str) -> None:
        """
        Handle user interruption. This function will be called when the agent is interrupted.

        Args:
            heard_response: str - The part of response heard before interruption
        """
        logger.warning(
            """Agent: No interrupt handler set. The agent may not handle interruptions
            correctly. The AI may not be able to understand that it was interrupted."""
        )
        pass

    @abstractmethod
    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        """
        Load the agent's working memory from chat history

        Args:
            conf_uid: str - Configuration ID
            history_uid: str - History ID
        """
        pass
