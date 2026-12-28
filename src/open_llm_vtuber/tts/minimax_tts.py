import json
import os

import requests
from loguru import logger
from .tts_interface import TTSInterface

# (connect, read) timeout in seconds
REQUEST_TIMEOUT = (10, 120)


class TTSEngine(TTSInterface):
    def __init__(
        self,
        group_id: str,
        api_key: str,
        model: str = "speech-02-turbo",
        voice_id: str = "male-qn-qingse",
        pronunciation_dict: str = "",
    ):
        self.group_id = group_id
        self.api_key = api_key
        self.model = model
        self.voice_id = voice_id
        self.pronunciation_dict = pronunciation_dict
        self.file_extension = "mp3"
        self.cache_dir = "cache"
        os.makedirs(self.cache_dir, exist_ok=True)

    def generate_audio(self, text: str, file_name_no_ext=None) -> str | None:
        file_name = self.generate_cache_file_name(file_name_no_ext, self.file_extension)
        url = "https://api.minimax.chat/v1/t2a_v2"
        headers = {
            "accept": "application/json, text/plain, */*",
            "content-type": "application/json",
            "authorization": "Bearer " + self.api_key,
        }

        # 处理 pronunciation_dict 字符串为 dict，如果为空则传 {"tone": []}
        try:
            pronunciation_dict = (
                json.loads(self.pronunciation_dict)
                if self.pronunciation_dict.strip()
                else {"tone": []}
            )
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse pronunciation_dict: {e}")
            pronunciation_dict = {"tone": []}

        body = {
            "model": self.model,
            "text": text,
            "stream": True,
            "voice_setting": {
                "voice_id": self.voice_id,
                "speed": 1.0,
                "vol": 1.0,
                "pitch": 0,
            },
            "pronunciation_dict": pronunciation_dict,
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": self.file_extension,
                "channel": 1,
            },
        }

        try:
            with requests.post(
                url,
                params={"GroupId": self.group_id},
                stream=True,
                headers=headers,
                data=json.dumps(body),
                timeout=REQUEST_TIMEOUT,
            ) as response:
                response.raise_for_status()
                audio = self._collect_audio(response.iter_lines())
        except requests.RequestException as e:
            logger.error(f"Exception in minimax_tts generate_audio: {e}")
            return None

        if not audio:
            logger.error("Minimax returned no audio.")
            return None

        with open(file_name, "wb") as f:
            f.write(audio)
        return file_name

    @staticmethod
    def _collect_audio(lines) -> bytes:
        """Join the hex audio chunks of a Minimax event stream."""
        audio = bytearray()
        for line in lines:
            if not line:
                continue
            if not line.startswith(b"data:"):
                # API errors arrive as a plain JSON body instead of events.
                logger.error(f"Unexpected Minimax response: {line[:300]!r}")
                continue
            try:
                data = json.loads(line[5:])
                # The final event repeats the whole clip next to "extra_info".
                if "data" in data and "extra_info" not in data:
                    if "audio" in data["data"]:
                        audio.extend(bytes.fromhex(data["data"]["audio"]))
            except (ValueError, TypeError) as e:
                logger.error(f"Failed to parse audio chunk: {e}")
        return bytes(audio)
