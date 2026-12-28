import copy
import warnings
from collections import deque
from enum import Enum

import numpy as np
import torch
from loguru import logger
from pydantic import BaseModel

from .vad_interface import VADInterface

# silero-vad loads its model with torch.jit.load, which torch announces as
# deprecated on every load. Only an upstream release can change that call.
warnings.filterwarnings(
    "ignore", message=r"`torch\.jit\.load` is deprecated", category=FutureWarning
)

# Longest utterance kept in memory before it is handed over for transcription.
MAX_UTTERANCE_SECONDS = 60


class SileroVADConfig(BaseModel):
    orig_sr: int = 16000
    target_sr: int = 16000
    prob_threshold: float = 0.4
    db_threshold: int = 60
    required_hits: int = 3  # 3 * (0.032) = 0.1s
    required_misses: int = 24  # 24 * (0.032) = 0.8s
    smoothing_window: int = 5


class VADEngine(VADInterface):
    def __init__(
        self,
        orig_sr: int = 16000,
        target_sr: int = 16000,
        prob_threshold: float = 0.4,
        db_threshold: int = 60,
        required_hits: int = 3,
        required_misses: int = 24,
        smoothing_window: int = 5,
    ):
        self.config = SileroVADConfig(
            orig_sr=orig_sr,
            target_sr=target_sr,
            prob_threshold=prob_threshold,
            db_threshold=db_threshold,
            required_hits=required_hits,
            required_misses=required_misses,
            smoothing_window=smoothing_window,
        )
        self.window_size_samples = 512 if self.config.target_sr == 16000 else 256
        # 512 / 16000 = 0.032s
        self.model = self.load_vad_model()
        self._reset_stream()

    def _reset_stream(self) -> None:
        """Forget everything about the current audio stream."""
        self.state = StateMachine(self.config)
        self._pending = np.empty(0, dtype=np.float32)

    def new_session(self) -> "VADEngine":
        """Create an engine with its own state machine and model state.

        The Silero model is recurrent, so sharing one instance between clients
        would mix their audio. The new session loads its model on first use.

        Returns:
            An independent engine with the same configuration.
        """
        session = copy.copy(self)
        session.model = None
        session._reset_stream()
        return session

    def load_vad_model(self):
        """Load the Silero VAD model.

        Returns:
            The loaded model.

        Raises:
            ImportError: If the optional ``silero-vad`` package is missing.
        """
        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise ImportError(
                "vad_model 'silero_vad' needs the optional 'silero-vad' package. "
                "Install it with `uv add silero-vad`, or set "
                "vad_config.vad_model to null."
            ) from exc

        logger.info("Loading Silero-VAD model...")
        return load_silero_vad()

    def detect_speech(self, audio_data: list[float]):
        """Run voice activity detection on the next part of an audio stream.

        Samples that do not fill a whole model window are kept and processed
        with the next call.

        Args:
            audio_data: Mono float samples in the range [-1, 1].

        Yields:
            ``b"<|PAUSE|>"`` when speech starts, ``b"<|RESUME|>"`` when it ends,
            and the 16-bit PCM bytes of each detected utterance.
        """
        if self.model is None:
            self.model = self.load_vad_model()

        audio_np = np.concatenate(
            (self._pending, np.array(audio_data, dtype=np.float32).reshape(-1))
        )
        usable = len(audio_np) - len(audio_np) % self.window_size_samples
        self._pending = audio_np[usable:].copy()

        for i in range(0, usable, self.window_size_samples):
            chunk_np = audio_np[i : i + self.window_size_samples]
            chunk = torch.from_numpy(chunk_np.copy())

            with torch.no_grad():
                speech_prob = self.model(chunk, self.config.target_sr).item()

            # detected a sequence of voice bytes
            for _probs, _dbs, voice in self.state.get_result(speech_prob, chunk_np):
                yield bytes(voice)


# Define state enumeration
class State(Enum):
    IDLE = 1  # Idle state, waiting for speech
    ACTIVE = 2  # Speech detection state
    INACTIVE = 3  # Speech end state (silence state)


class StateMachine:
    def __init__(self, config: SileroVADConfig):
        self.state = State.IDLE
        self.prob_threshold = config.prob_threshold
        self.db_threshold = config.db_threshold
        self.required_hits = config.required_hits
        self.required_misses = config.required_misses
        self.smoothing_window = config.smoothing_window
        self.max_utterance_bytes = MAX_UTTERANCE_SECONDS * config.target_sr * 2

        self.probs = []
        self.dbs = []
        self.bytes = bytearray()
        self.miss_count = 0
        self.hit_count = 0

        self.prob_window = deque(maxlen=self.smoothing_window)
        self.db_window = deque(maxlen=self.smoothing_window)

        self.pre_buffer = deque(maxlen=20)

    @classmethod
    def calculate_db(cls, audio_data: np.ndarray) -> float:
        rms = np.sqrt(np.mean(np.square(audio_data)))
        return 20 * np.log10(rms + 1e-7) if rms > 0 else -np.inf

    def update(self, chunk_bytes, prob, db):
        self.probs.append(prob)
        self.dbs.append(db)
        self.bytes.extend(chunk_bytes)

    def reset_buffers(self):
        self.probs.clear()
        self.dbs.clear()
        self.bytes.clear()

    def get_smoothed_values(self, prob, db):
        self.prob_window.append(prob)
        self.db_window.append(db)
        smoothed_prob = np.mean(self.prob_window)
        smoothed_db = np.mean(self.db_window)
        return smoothed_prob, smoothed_db

    def _finish_utterance(self):
        """Return to idle, yielding the buffered speech if it is long enough."""
        self.state = State.IDLE
        self.miss_count = 0
        self.hit_count = 0
        yield [], [], b"<|RESUME|>"
        # Shorter bursts are noise: they are dropped, never carried over.
        if len(self.probs) > 30:
            pre_bytes = b"".join(self.pre_buffer)
            yield list(self.probs), list(self.dbs), pre_bytes + self.bytes
        self.reset_buffers()
        self.pre_buffer.clear()

    def process(self, prob, float_chunk_np: np.ndarray):
        int_chunk_np = np.clip(float_chunk_np, -1.0, 1.0) * 32767
        chunk_bytes = int_chunk_np.astype(np.int16).tobytes()
        db = self.calculate_db(int_chunk_np)

        # Obtain the smoothed prob and db
        smoothed_prob, smoothed_db = self.get_smoothed_values(prob, db)
        is_speech = (
            smoothed_prob >= self.prob_threshold and smoothed_db >= self.db_threshold
        )

        if self.state == State.IDLE:
            self.hit_count = self.hit_count + 1 if is_speech else 0
            if is_speech and self.hit_count >= self.required_hits:
                self.state = State.ACTIVE
                self.update(chunk_bytes, smoothed_prob, smoothed_db)
                self.hit_count = 0
                yield [], [], b"<|PAUSE|>"
            else:
                # The chunk that starts speech is already in ``bytes``; only
                # earlier chunks belong to the pre-roll.
                self.pre_buffer.append(chunk_bytes)
            return

        self.update(chunk_bytes, smoothed_prob, smoothed_db)

        if self.state == State.ACTIVE:
            if is_speech:
                self.miss_count = 0
            else:
                self.miss_count += 1
                if self.miss_count >= self.required_misses:
                    self.state = State.INACTIVE
                    self.miss_count = 0
        elif is_speech:
            self.hit_count += 1
            if self.hit_count >= self.required_hits:
                self.state = State.ACTIVE
                self.hit_count = 0
                self.miss_count = 0
        else:
            self.hit_count = 0
            self.miss_count += 1
            if self.miss_count >= self.required_misses:
                yield from self._finish_utterance()
                return

        if len(self.bytes) >= self.max_utterance_bytes:
            logger.warning(
                f"Utterance reached {MAX_UTTERANCE_SECONDS}s; ending it early."
            )
            yield from self._finish_utterance()

    def get_result(self, input_num, chunk_np):
        yield from self.process(input_num, chunk_np)
