import asyncio
import json
import re
import uuid
from datetime import datetime
from functools import partial
from typing import List, Optional, Dict
from loguru import logger

from ..agent.output_types import DisplayText, Actions
from ..live2d_model import Live2dModel
from ..tts.tts_interface import TTSInterface
from ..utils.stream_audio import async_prepare_audio_payload, prepare_audio_payload
from .types import WebSocketSend

# Sentences of one reply synthesized at the same time. More than this overloads
# local engines and trips the rate limits of hosted ones.
MAX_CONCURRENT_TTS = 4


class TTSTaskManager:
    """Manages TTS tasks and ensures ordered delivery to frontend while allowing parallel TTS generation"""

    def __init__(self) -> None:
        self.task_list: List[asyncio.Task] = []
        self._lock = asyncio.Lock()
        # Queue to store ordered payloads
        self._payload_queue: asyncio.Queue[Dict] = asyncio.Queue()
        # Task to handle sending payloads in order
        self._sender_task: Optional[asyncio.Task] = None
        # Counter for maintaining order
        self._sequence_counter = 0
        self._next_sequence_to_send = 0
        self._synthesis_slots = asyncio.Semaphore(MAX_CONCURRENT_TTS)

    async def speak(
        self,
        tts_text: str,
        display_text: DisplayText,
        actions: Optional[Actions],
        live2d_model: Live2dModel,
        tts_engine: TTSInterface,
        websocket_send: WebSocketSend,
    ) -> None:
        """
        Queue a TTS task while maintaining order of delivery.

        Args:
            tts_text: Text to synthesize
            display_text: Text to display in UI
            actions: Live2D model actions
            live2d_model: Live2D model instance
            tts_engine: TTS engine instance
            websocket_send: WebSocket send function
        """
        if len(re.sub(r'[\s.,!?，。！？\'"』」）】\s]+', "", tts_text)) == 0:
            logger.debug("Empty TTS text, sending silent display payload")
            # Get current sequence number for silent payload
            current_sequence = self._sequence_counter
            self._sequence_counter += 1

            # Start sender task if not running
            if not self._sender_task or self._sender_task.done():
                self._sender_task = asyncio.create_task(
                    self._process_payload_queue(websocket_send)
                )

            await self._send_silent_payload(display_text, actions, current_sequence)
            return

        logger.debug(
            f"🏃Queuing TTS task for: '''{tts_text}''' (by {display_text.name})"
        )

        # Get current sequence number
        current_sequence = self._sequence_counter
        self._sequence_counter += 1

        # Start sender task if not running
        if not self._sender_task or self._sender_task.done():
            self._sender_task = asyncio.create_task(
                self._process_payload_queue(websocket_send)
            )

        # Create and queue the TTS task
        task = asyncio.create_task(
            self._process_tts(
                tts_text=tts_text,
                display_text=display_text,
                actions=actions,
                live2d_model=live2d_model,
                tts_engine=tts_engine,
                sequence_number=current_sequence,
            )
        )
        self.task_list.append(task)

    async def _process_payload_queue(self, websocket_send: WebSocketSend) -> None:
        """
        Process and send payloads in correct order.
        Runs continuously until all payloads are processed.
        """
        buffered_payloads: Dict[int, Dict] = {}
        # clear() replaces the queue; this task stays with its own.
        queue = self._payload_queue

        while True:
            try:
                payload, sequence_number = await queue.get()
            except asyncio.CancelledError:
                break

            try:
                buffered_payloads[sequence_number] = payload

                # Send payloads in order
                while self._next_sequence_to_send in buffered_payloads:
                    next_payload = buffered_payloads.pop(self._next_sequence_to_send)
                    try:
                        await websocket_send(json.dumps(next_payload))
                    except Exception as e:
                        # Keep draining, or wait_for_delivery would hang.
                        logger.error(f"Failed to send audio payload: {e}")
                    self._next_sequence_to_send += 1
            finally:
                queue.task_done()

    async def wait_for_delivery(self) -> None:
        """Wait until every queued audio payload has been sent in sequence."""
        await self._payload_queue.join()

    @property
    def has_output(self) -> bool:
        """Whether this manager has queued any audible or silent output."""
        return self._sequence_counter > 0

    async def _send_silent_payload(
        self,
        display_text: DisplayText,
        actions: Optional[Actions],
        sequence_number: int,
    ) -> None:
        """Queue a silent audio payload"""
        audio_payload = prepare_audio_payload(
            audio_path=None,
            display_text=display_text,
            actions=actions,
        )
        await self._payload_queue.put((audio_payload, sequence_number))

    async def _process_tts(
        self,
        tts_text: str,
        display_text: DisplayText,
        actions: Optional[Actions],
        live2d_model: Live2dModel,
        tts_engine: TTSInterface,
        sequence_number: int,
    ) -> None:
        """Process TTS generation and queue the result for ordered delivery"""
        audio_file_path = None
        generation = None
        try:
            async with self._synthesis_slots:
                generation = asyncio.ensure_future(
                    self._generate_audio(tts_engine, tts_text)
                )
                # Engines that run in a thread cannot be stopped, so let the
                # synthesis finish and delete whatever it produces.
                audio_file_path = await asyncio.shield(generation)
            payload = await async_prepare_audio_payload(
                audio_path=audio_file_path,
                display_text=display_text,
                actions=actions,
            )
            # Queue the payload with its sequence number
            await self._payload_queue.put((payload, sequence_number))

        except asyncio.CancelledError:
            if generation and not audio_file_path:
                generation.add_done_callback(
                    partial(self._remove_late_file, tts_engine)
                )
            raise

        except Exception as e:
            logger.error(f"Error preparing audio payload: {e}")
            # Queue silent payload for error case
            payload = prepare_audio_payload(
                audio_path=None,
                display_text=display_text,
                actions=actions,
            )
            await self._payload_queue.put((payload, sequence_number))

        finally:
            if audio_file_path:
                tts_engine.remove_file(audio_file_path)
                logger.debug("Audio cache file cleaned.")

    @staticmethod
    def _remove_late_file(tts_engine: TTSInterface, generation: asyncio.Task) -> None:
        """Delete the file of a synthesis whose reply was cancelled."""
        if generation.cancelled() or generation.exception():
            return
        if generation.result():
            tts_engine.remove_file(generation.result())

    async def _generate_audio(self, tts_engine: TTSInterface, text: str) -> str:
        """Generate audio file from text"""
        logger.debug(f"🏃Generating audio for '''{text}'''...")
        return await tts_engine.async_generate_audio(
            text=text,
            file_name_no_ext=f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}",
        )

    def clear(self) -> None:
        """Clear all pending tasks and reset state"""
        for task in self.task_list:
            task.cancel()
        self.task_list.clear()
        if self._sender_task:
            self._sender_task.cancel()
            # A cancelled task is not "done" yet; drop it so that the next
            # speak() starts a new sender.
            self._sender_task = None
        self._sequence_counter = 0
        self._next_sequence_to_send = 0
        # Create a new queue to clear any pending items
        self._payload_queue = asyncio.Queue()
