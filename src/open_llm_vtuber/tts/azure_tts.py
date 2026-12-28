import sys
import os
from xml.sax.saxutils import escape, quoteattr

import azure.cognitiveservices.speech as speechsdk
from loguru import logger
from .tts_interface import TTSInterface

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)


class TTSEngine(TTSInterface):
    temp_audio_file = "temp"
    file_extension = "wav"
    new_audio_dir = "cache"

    def __init__(self, api_key, region, voice, pitch=0, rate=1.0):
        """
        Initialize the Azure Text-to-Speech service
        api_key: str
            the Azure API key. Default is the value in api_keys.py
        region: str
            the Azure region. Default is the value in api_keys.py
        voice: str
            the voice to use. Default is the value in api_keys.py
        pitch: int
            the pitch adjustment. (percentage, from -100 to 100) Default is 0 (no adjustment)
        rate: float
            the speaking rate. Default is 1.0 (normal speed)
        """
        # This example requires environment variables named "SPEECH_KEY" and "SPEECH_REGION"
        self.speech_config = speechsdk.SpeechConfig(subscription=api_key, region=region)
        # The language of the voice that speaks.
        self.speech_config.speech_synthesis_voice_name = voice

        # Initialize pitch and rate
        self.voice = voice
        self.pitch = pitch
        self.rate = rate

        os.makedirs(self.new_audio_dir, exist_ok=True)

    def generate_audio(self, text, file_name_no_ext=None):
        """
        Generate speech audio file using TTS.
        text: str
            the text to speak
        file_name_no_ext: str
            name of the file without extension

        Returns:
        str | None: the path to the generated audio file, or None when nothing
            was synthesized
        """
        if not isinstance(text, str) or not text.strip():
            logger.warning(f"AzureTTS: There is no text to speak: {text!r}")
            return None

        file_name = self.generate_cache_file_name(file_name_no_ext, self.file_extension)
        file_audio_config = speechsdk.audio.AudioOutputConfig(filename=file_name)
        speech_synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=self.speech_config, audio_config=file_audio_config
        )

        result = speech_synthesizer.speak_ssml(self._build_ssml(text.strip()))

        if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
            logger.info(f">> Speech synthesized for text [{text}]")
            return file_name

        if result.reason == speechsdk.ResultReason.Canceled:
            details = result.cancellation_details
            logger.error(f"Speech synthesis canceled: {details.reason}")
            if details.reason == speechsdk.CancellationReason.Error:
                logger.error(f"Error details: {details.error_details}")
                logger.error("Did you set the speech resource key and region values?")
        else:
            logger.error(f"Speech synthesis failed: {result.reason}")
        self.discard_partial_file(file_name)
        return None

    def _build_ssml(self, text: str) -> str:
        """Wrap text in SSML to adjust pitch and rate, escaping every value."""
        return (
            '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            'xml:lang="en-US">'
            f"<voice name={quoteattr(str(self.voice))}>"
            f"<prosody pitch={quoteattr(f'{self.pitch}%')} "
            f"rate={quoteattr(str(self.rate))}>"
            f"{escape(text)}"
            "</prosody></voice></speak>"
        )
