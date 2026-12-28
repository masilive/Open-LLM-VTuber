from typing import Any, Callable, Collection, Dict, List, Optional, Tuple, Union
import asyncio
import json
from loguru import logger
from fastapi import WebSocket
import numpy as np

from ..agent.output_types import AudioOutput, SentenceOutput

from .conversation_utils import (
    create_batch_input,
    process_agent_output,
    show_approval_request,
    process_user_input,
    finalize_conversation_turn,
    cleanup_conversation,
    EMOJI_LIST,
)
from .types import (
    BroadcastFunc,
    GroupConversationState,
    BroadcastContext,
    WebSocketSend,
)
from ..service_context import ServiceContext
from ..chat_history_manager import store_message
from .tts_manager import TTSTaskManager

# Turns in a row without a reply before the conversation stops.
MAX_CONSECUTIVE_FAILURES = 3


async def process_group_conversation(
    client_contexts: Dict[str, ServiceContext],
    client_connections: Dict[str, WebSocket],
    broadcast_func: BroadcastFunc,
    group_members: List[str],
    initiator_client_uid: str,
    user_input: Union[str, np.ndarray],
    images: Optional[List[Dict[str, Any]]] = None,
    session_emoji: str = np.random.choice(EMOJI_LIST),
    metadata: Optional[Dict[str, Any]] = None,
    group_id: Optional[str] = None,
    get_members: Optional[Callable[[], Collection[str]]] = None,
) -> None:
    """Process group conversation

    Args:
        client_contexts: Dictionary of client contexts
        client_connections: Dictionary of client WebSocket connections
        broadcast_func: Function to broadcast messages to group
        group_members: List of group member UIDs
        initiator_client_uid: UID of conversation initiator
        user_input: Text or audio input from user
        images: Optional list of image data
        session_emoji: Emoji identifier for the conversation
        metadata: Optional metadata for special processing flags
        group_id: ID of the group in the chat group manager
        get_members: Returns the current member UIDs; without it, the
            ``group_members`` collection is read again before every turn
    """
    group_id = group_id or f"group_{initiator_client_uid}"
    get_members = get_members or (lambda: group_members)

    # Create TTSTaskManager for each member
    tts_managers = {uid: TTSTaskManager() for uid in group_members}

    # Initialize state with group_id
    state = GroupConversationState(
        group_id=group_id,
        session_emoji=session_emoji,
        group_queue=list(group_members),
        memory_index={
            uid: 0 for uid in group_members
        },  # Initialize memory index for each member
    )
    members = list(group_members)

    try:
        logger.info(f"Group Conversation Chain {session_emoji} started!")

        # Initialize group conversation context for each AI
        init_group_conversation_contexts(client_contexts, members)

        # Get human name from initiator context
        initiator_context = client_contexts.get(initiator_client_uid)
        human_name = (
            initiator_context.character_config.human_name
            if initiator_context
            else "Human"
        )

        # Process initial input
        input_text = await process_group_input(
            user_input=user_input,
            initiator_context=initiator_context,
            initiator_ws_send=client_connections[initiator_client_uid].send_text,
            broadcast_func=broadcast_func,
            group_members=members,
            initiator_client_uid=initiator_client_uid,
        )

        if not (input_text or "").strip() and not images:
            logger.info("Ignoring empty group input")
            await broadcast_chain_end(broadcast_func, members)
            return

        # Only the sender's own character hears it: their reply may approve a
        # tool call that character is holding, and nobody else's.
        if not (metadata and metadata.get("proactive_speak")):
            initiator_context.agent_engine.observe_user_message(input_text)

        # Check if we should skip storing this input to history
        skip_history = metadata and metadata.get("skip_history", False)

        if not skip_history:
            store_group_message(
                client_contexts,
                members,
                role="human",
                content=input_text,
                name=human_name,
            )
        else:
            logger.debug("Skipping storing proactive speak input to group history")

        state.conversation_history = [f"{human_name}: {input_text}"]

        is_first_responder = True
        consecutive_failures = 0
        # Main conversation loop
        while True:
            # Members leave and disconnect while the conversation runs.
            current = [
                uid
                for uid in list(get_members())
                if uid in client_contexts and uid in client_connections
            ]
            state.group_queue = [uid for uid in state.group_queue if uid in current]
            if len(current) < 2 or not state.group_queue:
                logger.info(f"Group {group_id} dissolved; ending its conversation")
                break
            members = current

            current_member_uid = state.group_queue.pop(0)

            # Only pass metadata to the first responder
            current_metadata = None
            if is_first_responder:
                current_metadata = metadata
                is_first_responder = False

            try:
                replied = await handle_group_member_turn(
                    current_member_uid=current_member_uid,
                    state=state,
                    client_contexts=client_contexts,
                    client_connections=client_connections,
                    broadcast_func=broadcast_func,
                    group_members=members,
                    images=images,
                    tts_manager=tts_managers[current_member_uid],
                    metadata=current_metadata,
                )
            except Exception as e:
                logger.exception(f"Error in group member turn: {e}")
                await handle_member_error(
                    broadcast_func,
                    members,
                    "Error in conversation. See the server logs for details.",
                )
                replied = False

            consecutive_failures = 0 if replied else consecutive_failures + 1
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                logger.error(f"Stopping group {group_id} after repeated failures")
                await handle_member_error(
                    broadcast_func,
                    members,
                    "Group conversation stopped: the AI did not reply several times in a row.",
                )
                break

        await broadcast_chain_end(broadcast_func, members)

    except asyncio.CancelledError:
        logger.info(
            f"🤡👍 Group Conversation {session_emoji} cancelled because interrupted."
        )
        raise
    except Exception as e:
        logger.exception(f"Error in group conversation chain: {e}")
        await handle_member_error(
            broadcast_func,
            members,
            "Fatal error in conversation. See the server logs for details.",
        )
        await broadcast_chain_end(broadcast_func, members)
        raise
    finally:
        # Cleanup all TTS managers
        for tts_manager in tts_managers.values():
            cleanup_conversation(tts_manager, session_emoji)
        # Clean up
        GroupConversationState.remove_state(state.group_id)


def init_group_conversation_contexts(
    client_contexts: Dict[str, ServiceContext],
    group_members: Optional[Collection[str]] = None,
) -> None:
    """Initialize group conversation context for each AI participant

    Args:
        client_contexts: Contexts of all connected clients
        group_members: Members of this group; all clients when omitted
    """
    contexts = [
        context
        for uid, context in client_contexts.items()
        if group_members is None or uid in group_members
    ]
    ai_names = [ctx.character_config.character_name for ctx in contexts]

    for context in contexts:
        agent = context.agent_engine
        if hasattr(agent, "start_group_conversation"):
            agent.start_group_conversation(
                human_name="Human",
                ai_participants=[
                    name
                    for name in ai_names
                    if name != context.character_config.character_name
                ],
            )
            logger.debug(
                f"Initialized group conversation context for "
                f"{context.character_config.character_name}"
            )


def store_group_message(
    client_contexts: Dict[str, ServiceContext],
    group_members: Collection[str],
    **message: Any,
) -> None:
    """Append a message to the history of every member still connected

    Args:
        client_contexts: Contexts of all connected clients
        group_members: Members whose history receives the message
        **message: Fields passed to ``store_message``
    """
    for member_uid in list(group_members):
        member_context = client_contexts.get(member_uid)
        if member_context is None:
            continue
        store_message(
            conf_uid=member_context.character_config.conf_uid,
            history_uid=member_context.history_uid,
            **message,
        )


async def process_group_input(
    user_input: Union[str, np.ndarray],
    initiator_context: ServiceContext,
    initiator_ws_send: WebSocketSend,
    broadcast_func: BroadcastFunc,
    group_members: List[str],
    initiator_client_uid: str,
) -> str:
    """Process and broadcast user input to group"""
    input_text = await process_user_input(
        user_input, initiator_context.asr_engine, initiator_ws_send
    )
    await broadcast_transcription(
        broadcast_func, group_members, input_text, initiator_client_uid
    )
    return input_text


async def broadcast_transcription(
    broadcast_func: BroadcastFunc,
    group_members: List[str],
    text: str,
    exclude_uid: str,
) -> None:
    """Broadcast transcription to group members"""
    await broadcast_func(
        group_members,
        {
            "type": "user-input-transcription",
            "text": text,
        },
        exclude_uid,
    )


async def handle_group_member_turn(
    current_member_uid: str,
    state: GroupConversationState,
    client_contexts: Dict[str, ServiceContext],
    client_connections: Dict[str, WebSocket],
    broadcast_func: BroadcastFunc,
    group_members: List[str],
    images: Optional[List[Dict[str, Any]]],
    tts_manager: TTSTaskManager,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Handle a single group member's conversation turn

    Returns:
        bool: Whether the member produced a reply
    """
    # Update current speaker before processing
    state.current_speaker_uid = current_member_uid

    await broadcast_thinking_state(broadcast_func, group_members)

    context = client_contexts[current_member_uid]
    current_ws_send = client_connections[current_member_uid].send_text

    new_messages = state.conversation_history[state.memory_index[current_member_uid] :]
    new_context = "\n".join(new_messages) if new_messages else ""

    batch_input = create_batch_input(
        input_text=new_context,
        images=images,
        from_name="Human",
        metadata=metadata,
    )

    logger.info(
        f"AI {context.character_config.character_name} "
        f"(client {current_member_uid}) receiving context:\n{new_context}"
    )

    full_response, failed = await process_member_response(
        context=context,
        batch_input=batch_input,
        current_ws_send=current_ws_send,
        tts_manager=tts_manager,
        broadcast_func=broadcast_func,
        group_members=group_members,
    )

    try:
        if tts_manager.has_output:
            await finalize_conversation_turn(
                tts_manager=tts_manager,
                websocket_send=current_ws_send,
                client_uid=current_member_uid,
                broadcast_ctx=BroadcastContext(
                    broadcast_func=broadcast_func,
                    group_members=group_members,
                    current_client_uid=current_member_uid,
                ),
            )
    finally:
        # Numbering restarts with every turn of this member.
        tts_manager.clear()

    if full_response and not failed:
        ai_message = f"{context.character_config.character_name}: {full_response}"
        state.conversation_history.append(ai_message)
        logger.info(f"Appended complete response: {ai_message}")

        store_group_message(
            client_contexts,
            group_members,
            role="ai",
            content=full_response,
            name=context.character_config.character_name,
            avatar=context.character_config.avatar,
        )

    state.memory_index[current_member_uid] = len(state.conversation_history)
    state.group_queue.append(current_member_uid)

    # Clear speaker after turn completes
    state.current_speaker_uid = None
    return bool(full_response) and not failed


async def broadcast_chain_end(
    broadcast_func: BroadcastFunc, group_members: List[str]
) -> None:
    """Tell the group that no further turn follows"""
    await broadcast_func(
        group_members,
        {"type": "control", "text": "conversation-chain-end"},
    )


async def broadcast_thinking_state(
    broadcast_func: BroadcastFunc, group_members: List[str]
) -> None:
    """Broadcast thinking state to group"""
    await broadcast_func(
        group_members,
        {"type": "control", "text": "conversation-chain-start"},
    )
    await broadcast_func(
        group_members,
        {"type": "full-text", "text": "Thinking..."},
    )


async def handle_member_error(
    broadcast_func: BroadcastFunc,
    group_members: List[str],
    error_message: str,
) -> None:
    """Handle and broadcast member error"""
    await broadcast_func(
        group_members,
        {
            "type": "error",
            "message": error_message,
        },
    )


async def process_member_response(
    context: ServiceContext,
    batch_input: Any,
    current_ws_send: WebSocketSend,
    tts_manager: TTSTaskManager,
    broadcast_func: Optional[BroadcastFunc] = None,
    group_members: Optional[List[str]] = None,
) -> Tuple[str, bool]:
    """Process group member's response, handling text/audio and tool status events.

    Returns:
        Tuple[str, bool]: The reply text and whether generating it failed
    """
    full_response = ""
    failed = False

    try:
        # agent.chat now yields Union[SentenceOutput, Dict[str, Any]]
        agent_output_stream = context.agent_engine.chat(batch_input)

        async for output_item in agent_output_stream:
            if (
                isinstance(output_item, dict)
                and output_item.get("type") == "tool_call_status"
            ):
                if broadcast_func and group_members:
                    logger.debug(f"Broadcasting tool status update: {output_item}")
                    output_item["name"] = context.character_config.character_name
                    await broadcast_func(group_members, output_item)
                    await show_approval_request(
                        output_item,
                        context.character_config,
                        context.live2d_model,
                        context.tts_engine,
                        current_ws_send,
                        tts_manager,
                    )
                else:
                    logger.warning(
                        "Cannot broadcast tool status: broadcast_func or group_members missing."
                    )
            elif isinstance(output_item, (SentenceOutput, AudioOutput)):
                # Handle SentenceOutput or AudioOutput: Send to current user, broadcast audio later if needed
                response_part = await process_agent_output(
                    output=output_item,
                    character_config=context.character_config,
                    live2d_model=context.live2d_model,
                    tts_engine=context.tts_engine,
                    websocket_send=current_ws_send,  # Send TTS/display text directly to speaker's client
                    tts_manager=tts_manager,
                    translate_engine=context.translate_engine,
                )
                full_response += response_part  # Accumulate text response
            else:
                logger.warning(
                    f"Received unexpected item type from agent chat stream: {type(output_item)}"
                )

    except Exception as e:
        logger.exception(f"Error processing group member response stream: {e}")
        failed = True
        await current_ws_send(
            json.dumps(
                {
                    "type": "error",
                    "message": "Error processing response. See the server logs for details.",
                }
            )
        )

    failed = failed or getattr(context.agent_engine, "last_response_failed", False)
    return full_response, failed
