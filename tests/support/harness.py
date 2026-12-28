"""Run the real server with deterministic in-process engines.

The harness keeps every transport, route and conversation code path real and
replaces only the model-backed engines (ASR, TTS, agent). It is shared by the
end-to-end tests and the server benchmark so both exercise the same app.

Run from the repository root:

    uv run python -m tests.support.harness --port 12401
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import wave
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import uvicorn
from loguru import logger

from src.open_llm_vtuber.agent.agents.agent_interface import AgentInterface
from src.open_llm_vtuber.agent.input_types import BatchInput
from src.open_llm_vtuber.agent.output_types import (
    Actions,
    DisplayText,
    SentenceOutput,
)
from src.open_llm_vtuber.asr.asr_interface import ASRInterface
from src.open_llm_vtuber.config_manager import Config, read_yaml, validate_config
from src.open_llm_vtuber.live2d_model import Live2dModel
from src.open_llm_vtuber.server import WebSocketServer
from src.open_llm_vtuber.service_context import ServiceContext
from src.open_llm_vtuber.tts.tts_interface import TTSInterface

HARNESS_CONF_UID = "harness_conf"
FAKE_TRANSCRIPT = "transcribed speech"
FAIL_MARKER = "[fail]"
SLOW_MARKER = "[slow]"
SENTENCES = ("First sentence.", "Second sentence.", "Third sentence.")


class FakeASR(ASRInterface):
    """ASR engine that returns a fixed transcript."""

    def transcribe_np(self, audio: np.ndarray) -> str:
        """Return the fixed transcript for any audio."""
        return FAKE_TRANSCRIPT


class FakeTTS(TTSInterface):
    """TTS engine that writes a short deterministic WAV file."""

    def generate_audio(self, text: str, file_name_no_ext=None) -> str:
        """Write a 0.2 second tone and return its cache path."""
        path = self.generate_cache_file_name(file_name_no_ext, "wav")
        tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(3200) / 16000)
        with wave.open(path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes((tone * 32767).astype(np.int16).tobytes())
        return path


class FakeAgent(AgentInterface):
    """Agent that replies with fixed sentences and can fail or stall on demand."""

    async def chat(self, input_data: BatchInput) -> AsyncIterator[SentenceOutput]:
        """Yield three sentences, raising or stalling when the input asks for it."""
        text = " ".join(item.content for item in input_data.texts)
        if FAIL_MARKER in text:
            raise RuntimeError("fake agent failure")
        for sentence in SENTENCES:
            if SLOW_MARKER in text:
                await asyncio.sleep(2)
            yield SentenceOutput(
                display_text=DisplayText(text=sentence),
                tts_text=sentence,
                actions=Actions(),
            )

    def handle_interrupt(self, heard_response: str) -> None:
        """Ignore interrupts; the harness keeps no memory."""

    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        """Ignore history loading; the harness keeps no memory."""


def build_config(port: int, conf_uid: str = HARNESS_CONF_UID) -> Config:
    """Build a validated configuration from the default template.

    Args:
        port: Port the server will listen on.
        conf_uid: Chat-history namespace used by the harness.

    Returns:
        Validated configuration with MCP disabled.
    """
    data = read_yaml("config_templates/conf.default.yaml")
    data["system_config"]["host"] = "127.0.0.1"
    data["system_config"]["port"] = port
    character = data["character_config"]
    character["conf_uid"] = conf_uid
    agent = character["agent_config"]["agent_settings"]["basic_memory_agent"]
    agent["use_mcpp"] = False
    return validate_config(data)


def build_server(config: Config) -> WebSocketServer:
    """Create the real server around a context holding fake engines.

    Args:
        config: Validated configuration.

    Returns:
        A ready-to-serve ``WebSocketServer``.
    """
    context = ServiceContext()
    context.config = config
    context.system_config = config.system_config
    context.character_config = config.character_config
    context.live2d_model = Live2dModel(config.character_config.live2d_model_name)
    context.asr_engine = FakeASR()
    context.tts_engine = FakeTTS()
    context.agent_engine = FakeAgent()
    return WebSocketServer(config=config, default_context_cache=context)


def resident_memory_bytes() -> int:
    """Return this process's resident set size without extra dependencies."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        query(current_process(), ctypes.byref(counters), counters.cb)
        return counters.WorkingSetSize

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def add_memory_probe(server: WebSocketServer) -> None:
    """Expose ``/__harness__/memory`` ahead of the catch-all static mount."""

    async def memory() -> dict:
        return {"rss_bytes": resident_memory_bytes()}

    server.app.add_api_route("/__harness__/memory", memory)
    server.app.router.routes.insert(0, server.app.router.routes.pop())


def main() -> None:
    """Serve the harness until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=12401)
    parser.add_argument("--conf-uid", default=HARNESS_CONF_UID)
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    Path("cache").mkdir(exist_ok=True)

    server = build_server(build_config(args.port, args.conf_uid))
    add_memory_probe(server)
    uvicorn.run(server.app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
