import io
import os
import json
import re
import asyncio
import wave
from collections import deque
from uuid import uuid4
import numpy as np
from datetime import datetime
from fastapi import APIRouter, WebSocket, UploadFile, File, Request, Response
from starlette.responses import JSONResponse
from starlette.websockets import WebSocketDisconnect
from loguru import logger
from .service_context import ServiceContext
from .websocket_handler import WebSocketHandler
from .proxy_handler import ProxyHandler
from .security import OriginPolicy

MAX_ASR_UPLOAD_BYTES = 25 * 1024 * 1024
INLINE_DECODE_BYTES = 1024 * 1024
MAX_TTS_TEXT_CHARS = 5000
MAX_TTS_FILES = 100
ASR_SAMPLE_RATE = 16000
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n+")
# WebSocket close code for a policy violation.
POLICY_VIOLATION = 1008


def decode_wav(contents: bytes) -> np.ndarray:
    """Decode a 16-bit PCM WAV upload into 16 kHz mono float32 samples.

    Args:
        contents: Complete WAV file.

    Returns:
        Samples in the range [-1, 1].

    Raises:
        ValueError: If the data is not a non-empty 16-bit PCM WAV file.
    """
    try:
        with wave.open(io.BytesIO(contents), "rb") as wav_file:
            channels = wav_file.getnchannels()
            width = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError) as e:
        raise ValueError(f"Invalid WAV file: {e}") from e
    if width != 2 or channels < 1 or rate < 1:
        raise ValueError("Please ensure the file is 16-bit PCM WAV format")

    count = len(frames) // (width * channels) * channels
    samples = np.frombuffer(frames, dtype=np.int16, count=count).astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    samples /= 32768.0
    if samples.size == 0:
        raise ValueError("Empty audio data")
    if rate != ASR_SAMPLE_RATE:
        length = max(1, round(samples.size * ASR_SAMPLE_RATE / rate))
        samples = np.interp(
            np.linspace(0, samples.size - 1, length),
            np.arange(samples.size),
            samples,
        )
    return samples.astype(np.float32, copy=False)


def split_tts_sentences(text: str) -> list[str]:
    """Split text after sentence punctuation without breaking numbers like 3.14."""
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def init_client_ws_route(
    default_context_cache: ServiceContext,
    origin_policy: OriginPolicy | None = None,
) -> APIRouter:
    """
    Create and return API routes for handling the `/client-ws` WebSocket connections.

    Args:
        default_context_cache: Default service context cache for new sessions.
        origin_policy: Browser origin check; defaults to loopback-only rules.

    Returns:
        APIRouter: Configured router with WebSocket endpoint.
    """

    router = APIRouter()
    ws_handler = WebSocketHandler(default_context_cache)
    policy = origin_policy or OriginPolicy()

    @router.websocket("/client-ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket endpoint for client connections"""
        if not policy.check(websocket.headers, "/client-ws"):
            await websocket.close(code=POLICY_VIOLATION)
            return
        await websocket.accept()
        client_uid = str(uuid4())

        ws_handler.initializing_clients.add(client_uid)
        initialization_task = asyncio.create_task(
            ws_handler.handle_new_connection(websocket, client_uid)
        )
        communication_task = asyncio.create_task(
            ws_handler.handle_websocket_communication(websocket, client_uid)
        )

        try:
            done, _ = await asyncio.wait(
                {initialization_task, communication_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                exception = task.exception()
                if exception is not None:
                    raise exception

            if not communication_task.done():
                await communication_task
        except WebSocketDisconnect:
            await ws_handler.handle_disconnect(client_uid)
        except Exception as e:
            logger.error(f"Error in WebSocket connection: {e}")
            await ws_handler.handle_disconnect(client_uid)
            raise
        finally:
            for task in (initialization_task, communication_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                initialization_task, communication_task, return_exceptions=True
            )

    return router


def init_proxy_route(
    server_url: str, origin_policy: OriginPolicy | None = None
) -> APIRouter:
    """
    Create and return API routes for handling proxy connections.

    Args:
        server_url: The WebSocket URL of the actual server
        origin_policy: Browser origin check; defaults to loopback-only rules.

    Returns:
        APIRouter: Configured router with proxy WebSocket endpoint
    """
    router = APIRouter()
    proxy_handler = ProxyHandler(server_url)
    policy = origin_policy or OriginPolicy()

    @router.websocket("/proxy-ws")
    async def proxy_endpoint(websocket: WebSocket):
        """WebSocket endpoint for proxy connections"""
        if not policy.check(websocket.headers, "/proxy-ws"):
            await websocket.close(code=POLICY_VIOLATION)
            return
        try:
            await proxy_handler.handle_client_connection(websocket)
        except Exception as e:
            logger.error(f"Error in proxy connection: {e}")
            raise

    return router


def init_webtool_routes(
    default_context_cache: ServiceContext,
    origin_policy: OriginPolicy | None = None,
) -> APIRouter:
    """
    Create and return API routes for handling web tool interactions.

    Args:
        default_context_cache: Default service context cache for new sessions.
        origin_policy: Browser origin check; defaults to loopback-only rules.

    Returns:
        APIRouter: Configured router with WebSocket endpoint.
    """

    router = APIRouter()
    policy = origin_policy or OriginPolicy()
    tts_files: deque[str] = deque()

    def remember_tts_file(path: str) -> None:
        """Keep only the newest generated files; the page fetches them by URL."""
        tts_files.append(path)
        while len(tts_files) > MAX_TTS_FILES:
            default_context_cache.tts_engine.remove_file(tts_files.popleft())

    @router.get("/web-tool")
    async def web_tool_redirect():
        """Redirect /web-tool to /web_tool/index.html"""
        return Response(status_code=302, headers={"Location": "/web-tool/index.html"})

    @router.get("/web_tool")
    async def web_tool_redirect_alt():
        """Redirect /web_tool to /web_tool/index.html"""
        return Response(status_code=302, headers={"Location": "/web-tool/index.html"})

    @router.get("/live2d-models/info")
    async def get_live2d_folder_info():
        """Get information about available Live2D models"""
        live2d_dir = "live2d-models"
        if not os.path.exists(live2d_dir):
            return JSONResponse(
                {"error": "Live2D models directory not found"}, status_code=404
            )

        valid_characters = []
        supported_extensions = [".png", ".jpg", ".jpeg"]

        for entry in os.scandir(live2d_dir):
            if entry.is_dir():
                folder_name = entry.name.replace("\\", "/")
                model3_file = os.path.join(
                    live2d_dir, folder_name, f"{folder_name}.model3.json"
                ).replace("\\", "/")

                if os.path.isfile(model3_file):
                    # Find avatar file if it exists
                    avatar_file = None
                    for ext in supported_extensions:
                        avatar_path = os.path.join(
                            live2d_dir, folder_name, f"{folder_name}{ext}"
                        )
                        if os.path.isfile(avatar_path):
                            avatar_file = avatar_path.replace("\\", "/")
                            break

                    valid_characters.append(
                        {
                            "name": folder_name,
                            "avatar": avatar_file,
                            "model_path": model3_file,
                        }
                    )
        return JSONResponse(
            {
                "type": "live2d-models/info",
                "count": len(valid_characters),
                "characters": valid_characters,
            }
        )

    @router.post("/asr")
    async def transcribe_audio(request: Request, file: UploadFile = File(...)):
        """
        Endpoint for transcribing audio using the ASR engine
        """
        if not policy.check(request.headers, "/asr"):
            return JSONResponse({"error": "Origin not allowed"}, status_code=403)
        logger.info(f"Received audio file for transcription: {file.filename}")

        try:
            contents = await file.read(MAX_ASR_UPLOAD_BYTES + 1)
            if len(contents) > MAX_ASR_UPLOAD_BYTES:
                return JSONResponse({"error": "Audio file too large"}, status_code=413)

            # A thread hop costs more than decoding a short clip.
            if len(contents) <= INLINE_DECODE_BYTES:
                audio_array = decode_wav(contents)
            else:
                audio_array = await asyncio.to_thread(decode_wav, contents)
            text = await default_context_cache.asr_engine.async_transcribe_np(
                audio_array
            )
            logger.info(f"Transcription result: {text}")
            return {"text": text}

        except ValueError as e:
            logger.error(f"Audio format error: {e}")
            return JSONResponse({"error": str(e)}, status_code=400)
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            return JSONResponse(
                {"error": "Internal server error during transcription"},
                status_code=500,
            )

    @router.websocket("/tts-ws")
    async def tts_endpoint(websocket: WebSocket):
        """WebSocket endpoint for TTS generation"""
        if not policy.check(websocket.headers, "/tts-ws"):
            await websocket.close(code=POLICY_VIOLATION)
            return
        await websocket.accept()
        logger.info("TTS WebSocket connection established")

        try:
            while True:
                try:
                    data = await websocket.receive_json()
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {"status": "error", "message": "Invalid JSON"}
                    )
                    continue
                text = data.get("text") if isinstance(data, dict) else None
                if not text or not isinstance(text, str):
                    continue
                if len(text) > MAX_TTS_TEXT_CHARS:
                    await websocket.send_json(
                        {
                            "status": "error",
                            "message": f"Text exceeds {MAX_TTS_TEXT_CHARS} characters",
                        }
                    )
                    continue

                logger.info(f"Received text for TTS: {text}")

                try:
                    # Generate and send audio for each sentence
                    for sentence in split_tts_sentences(text):
                        file_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid4())[:8]}"
                        audio_path = (
                            await default_context_cache.tts_engine.async_generate_audio(
                                text=sentence, file_name_no_ext=file_name
                            )
                        )
                        if not audio_path:
                            raise RuntimeError("TTS engine produced no audio")
                        remember_tts_file(audio_path)
                        logger.info(
                            f"Generated audio for sentence: {sentence} at: {audio_path}"
                        )

                        await websocket.send_json(
                            {
                                "status": "partial",
                                # Browsers need URL separators, also on Windows.
                                "audioPath": audio_path.replace("\\", "/"),
                                "text": sentence,
                            }
                        )

                    # Send completion signal
                    await websocket.send_json({"status": "complete"})

                except WebSocketDisconnect:
                    raise
                except Exception as e:
                    logger.error(f"Error generating TTS: {e}")
                    await websocket.send_json(
                        {
                            "status": "error",
                            "message": "TTS generation failed. See the server log.",
                        }
                    )

        except WebSocketDisconnect:
            logger.info("TTS WebSocket client disconnected")
        except Exception as e:
            logger.error(f"Error in TTS WebSocket connection: {e}")
            await websocket.close()

    return router
