import asyncio
import json
from typing import Dict, Optional, Callable

import numpy as np
from fastapi import WebSocket
from loguru import logger

from ..chat_group import ChatGroupManager
from ..chat_history_manager import store_message
from ..service_context import ServiceContext
from ..utils.audio_buffer import AudioBuffer
from .group_conversation import process_group_conversation
from .single_conversation import process_single_conversation
from .conversation_utils import EMOJI_LIST
from .types import GroupConversationState
from prompts import prompt_loader


async def handle_conversation_trigger(
    msg_type: str,
    data: dict,
    client_uid: str,
    context: ServiceContext,
    websocket: WebSocket,
    client_contexts: Dict[str, ServiceContext],
    client_connections: Dict[str, WebSocket],
    chat_group_manager: ChatGroupManager,
    received_data_buffers: Dict[str, AudioBuffer],
    current_conversation_tasks: Dict[str, Optional[asyncio.Task]],
    broadcast_to_group: Callable,
) -> None:
    """Handle triggers that start a conversation"""
    metadata = None
    group = chat_group_manager.get_client_group(client_uid)
    is_group = bool(group) and len(group.members) > 1
    # Use group_id as task key for group conversations, client_uid otherwise
    task_key = group.group_id if is_group else client_uid
    running = current_conversation_tasks.get(task_key)

    if msg_type == "ai-speak-signal" and running and not running.done():
        # A proactive prompt never cuts off a conversation in progress.
        logger.debug(f"Ignoring proactive speak signal: {task_key} is busy")
        return

    if msg_type == "ai-speak-signal":
        try:
            # Get proactive speak prompt from config
            prompt_name = "proactive_speak_prompt"
            prompt_file = context.system_config.tool_prompts.get(prompt_name)
            if prompt_file:
                user_input = prompt_loader.load_util(prompt_file)
            else:
                logger.warning("Proactive speak prompt not configured, using default")
                user_input = "Please say something."
        except Exception as e:
            logger.error(f"Error loading proactive speak prompt: {e}")
            user_input = "Please say something."

        # Add metadata to indicate this is a proactive speak request
        # that should be skipped in both memory and history
        metadata = {
            "proactive_speak": True,
            "skip_memory": True,  # Skip storing in AI's internal memory
            "skip_history": True,  # Skip storing in local conversation history
        }

        await websocket.send_text(
            json.dumps(
                {
                    "type": "full-text",
                    "text": "AI wants to speak something...",
                }
            )
        )
    elif msg_type == "text-input":
        user_input = data.get("text", "")
    else:  # mic-audio-end
        user_input = received_data_buffers[client_uid].consume()

    images = data.get("images")
    session_emoji = np.random.choice(EMOJI_LIST)

    # Sending the signal above yielded to the event loop.
    running = current_conversation_tasks.get(task_key)

    if is_group:
        if running and not running.done():
            logger.info(f"Ignoring input: conversation {task_key} is still running")
            return

        logger.info(f"Starting new group conversation for {task_key}")

        def get_members() -> list:
            current = chat_group_manager.get_group_by_id(task_key)
            return list(current.members) if current else []

        current_conversation_tasks[task_key] = asyncio.create_task(
            process_group_conversation(
                client_contexts=client_contexts,
                client_connections=client_connections,
                broadcast_func=broadcast_to_group,
                group_members=list(group.members),
                initiator_client_uid=client_uid,
                user_input=user_input,
                images=images,
                session_emoji=session_emoji,
                metadata=metadata,
                group_id=task_key,
                get_members=get_members,
            )
        )
    else:
        if running and not running.done():
            # Two replies at once would interleave audio and memory.
            running.cancel()
            await asyncio.wait({running})

        current_conversation_tasks[client_uid] = asyncio.create_task(
            process_single_conversation(
                context=context,
                websocket_send=websocket.send_text,
                client_uid=client_uid,
                user_input=user_input,
                images=images,
                session_emoji=session_emoji,
                metadata=metadata,
            )
        )


async def handle_individual_interrupt(
    client_uid: str,
    current_conversation_tasks: Dict[str, Optional[asyncio.Task]],
    context: ServiceContext,
    heard_response: str,
):
    """Stop the client's running conversation and remember what was heard"""
    task = current_conversation_tasks.get(client_uid)
    if not task or task.done():
        # Nothing to interrupt: the last reply stays as it is.
        return

    task.cancel()
    await asyncio.wait({task})
    logger.info("🛑 Conversation task was successfully interrupted")

    try:
        context.agent_engine.handle_interrupt(heard_response)
    except Exception as e:
        logger.error(f"Error handling interrupt: {e}")

    if context.history_uid:
        _store_interrupt(context, context, heard_response)


def _store_interrupt(
    context: ServiceContext, speaker: ServiceContext, heard_response: str
) -> None:
    """Record an interrupted reply of ``speaker`` in the history of ``context``"""
    if heard_response:
        store_message(
            conf_uid=context.character_config.conf_uid,
            history_uid=context.history_uid,
            role="ai",
            content=heard_response,
            name=speaker.character_config.character_name,
            avatar=speaker.character_config.avatar,
        )
    store_message(
        conf_uid=context.character_config.conf_uid,
        history_uid=context.history_uid,
        role="system",
        content="[Interrupted by user]",
    )


async def handle_group_interrupt(
    group_id: str,
    heard_response: str,
    current_conversation_tasks: Dict[str, Optional[asyncio.Task]],
    chat_group_manager: ChatGroupManager,
    client_contexts: Dict[str, ServiceContext],
    broadcast_to_group: Callable,
) -> None:
    """Handles interruption for a group conversation"""
    task = current_conversation_tasks.get(group_id)
    if not task or task.done():
        return

    # Get state and speaker info before cancellation
    state = GroupConversationState.get_state(group_id)
    speaker_uid = state.current_speaker_uid if state else None
    group = chat_group_manager.get_group_by_id(group_id)
    members = list(group.members) if group else []

    speaker = client_contexts.get(speaker_uid) if speaker_uid else None
    if speaker:
        logger.info(f"Found current speaker context for {speaker_uid}")
    elif members:
        logger.warning(f"No speaker context for group {group_id}, using first member")
        speaker_uid = members[0]
        speaker = client_contexts.get(speaker_uid)

    # Now cancel the task
    task.cancel()
    await asyncio.wait({task})
    logger.info(f"🛑 Group conversation {group_id} cancelled successfully.")

    current_conversation_tasks.pop(group_id, None)
    GroupConversationState.remove_state(group_id)  # Clean up state after we've used it

    if speaker:
        # The speaker goes first: agents may be shared, and only the first
        # call of an interrupt counts. Others did not say the heard words.
        ordered = sorted(members, key=lambda uid: uid != speaker_uid)
        for member_uid in ordered:
            member_context = client_contexts.get(member_uid)
            if not member_context:
                continue
            try:
                member_context.agent_engine.handle_interrupt(
                    heard_response if member_uid == speaker_uid else ""
                )
                _store_interrupt(member_context, speaker, heard_response)
            except Exception as e:
                logger.error(f"Error handling interrupt for {member_uid}: {e}")

    await broadcast_to_group(
        members,
        {
            "type": "interrupt-signal",
            "text": "conversation-interrupted",
        },
    )
