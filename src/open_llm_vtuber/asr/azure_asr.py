import os
import threading
import uuid
from typing import Callable

import azure.cognitiveservices.speech as speechsdk
import numpy as np
import soundfile as sf
from loguru import logger

from .asr_interface import ASRInterface

CACHE_DIR = "cache"
# Time allowed on top of the audio duration for Azure to finish recognizing.
RECOGNITION_GRACE_SECONDS = 30


class VoiceRecognition(ASRInterface):
    def __init__(
        self,
        subscription_key: str | None = None,
        region: str | None = None,
        languages: list[str] | None = None,
        callback: Callable = logger.info,
    ):
        subscription_key = subscription_key or os.getenv("AZURE_API_Key")
        region = region or os.getenv("AZURE_REGION")
        if not subscription_key or not region:
            raise ValueError(
                "Azure Speech Services requires both subscription_key and region. "
                "Please check your configuration."
            )

        self.subscription_key = subscription_key
        self.region = region
        self.callback = callback

        try:
            self.speech_config = speechsdk.SpeechConfig(
                subscription=self.subscription_key, region=self.region
            )

            # Set the languages for auto detection
            self.speech_config.set_property(
                speechsdk.PropertyId.SpeechServiceConnection_AutoDetectSourceLanguages,
                ",".join(languages or ["en-US", "zh-CN"]),
            )
        except Exception as e:
            logger.error(f"Failed to initialize Azure Speech Config: {e}")
            raise

    def transcribe_np(self, audio: np.ndarray) -> str:
        """Transcribe audio with Azure Speech Services.

        This blocks on the network; async callers use ``async_transcribe_np``,
        which runs it in a worker thread.

        Args:
            audio: Mono float audio sampled at 16 kHz.

        Returns:
            The recognized text, or an empty string when there is no speech.

        Raises:
            RuntimeError: If Azure reports an error or does not finish in time.
        """
        if len(audio) == 0:
            return ""
        temp_file = os.path.join(CACHE_DIR, f"{uuid.uuid4()}.wav")

        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            sf.write(temp_file, audio, self.SAMPLE_RATE, "PCM_16")
            return self._recognize_file(temp_file, len(audio) / self.SAMPLE_RATE)
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
        finally:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except OSError as e:
                logger.debug(f"Failed to remove temporary file {temp_file}: {e}")

    def _recognize_file(self, path: str, duration_seconds: float) -> str:
        """Recognize every utterance in a WAV file, not just the first one."""
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=self.speech_config,
            audio_config=speechsdk.AudioConfig(filename=path),
        )
        finished = threading.Event()
        texts: list[str] = []
        errors: list[str] = []

        def on_recognized(event) -> None:
            result = event.result
            if result.reason != speechsdk.ResultReason.RecognizedSpeech:
                logger.debug(f"No speech recognized: {result.reason}")
                return
            language = result.properties.get(
                speechsdk.PropertyId.SpeechServiceConnection_AutoDetectSourceLanguageResult
            )
            logger.debug(f"Detected language: {language}")
            if result.text:
                texts.append(result.text)

        def on_canceled(event) -> None:
            details = event.cancellation_details
            if details.reason == speechsdk.CancellationReason.Error:
                errors.append(f"{details.reason}: {details.error_details}")
            finished.set()

        recognizer.recognized.connect(on_recognized)
        recognizer.canceled.connect(on_canceled)
        recognizer.session_stopped.connect(lambda event: finished.set())

        recognizer.start_continuous_recognition()
        try:
            completed = finished.wait(duration_seconds + RECOGNITION_GRACE_SECONDS)
        finally:
            recognizer.stop_continuous_recognition()

        if errors:
            raise RuntimeError(f"Speech Recognition failed: {errors[0]}")
        if not completed:
            raise RuntimeError("Speech Recognition timed out")
        return " ".join(texts)
