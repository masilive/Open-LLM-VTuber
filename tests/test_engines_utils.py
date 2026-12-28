"""Audio payloads and microphone buffering."""

import base64
import io
import wave

import numpy as np
import pytest

from src.open_llm_vtuber.agent.output_types import Actions, DisplayText
from src.open_llm_vtuber.utils import audio_buffer, stream_audio
from src.open_llm_vtuber.utils.audio_buffer import AudioBuffer
from tests.test_engines_helpers import Recorder


def _wav(path, samples) -> str:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(1000)
        wav.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
    return str(path)


def test_volumes_are_normalized_to_the_loudest_chunk(tmp_path):
    path = _wav(tmp_path / "a.wav", [1000] * 20 + [500] * 20)

    payload = stream_audio.prepare_audio_payload(path)

    assert payload["volumes"] == [1.0, 0.5]
    assert payload["slice_length"] == 20
    with wave.open(io.BytesIO(base64.b64decode(payload["audio"]))) as wav:
        assert wav.getnframes() == 40


@pytest.mark.parametrize(
    "samples, volumes", [([0] * 40, [0.0, 0.0]), ([], [])], ids=["silent", "empty"]
)
def test_silent_or_empty_audio_is_not_an_error(tmp_path, samples, volumes):
    path = _wav(tmp_path / "a.wav", samples)

    assert stream_audio.prepare_audio_payload(path)["volumes"] == volumes


def test_payload_carries_text_and_actions():
    payload = stream_audio.prepare_audio_payload(
        None,
        display_text=DisplayText(text="hi"),
        actions=Actions(expressions=[1]),
        forwarded=True,
    )

    assert payload["audio"] is None
    assert payload["display_text"]["text"] == "hi"
    assert payload["actions"] == {"expressions": [1]}
    assert payload["forwarded"] is True


def test_unreadable_audio_is_reported(tmp_path):
    with pytest.raises(ValueError, match="Error loading") as error:
        stream_audio.prepare_audio_payload(str(tmp_path / "missing.wav"))

    assert isinstance(error.value.__cause__, FileNotFoundError)


async def test_async_payload_matches_the_sync_one(tmp_path):
    path = _wav(tmp_path / "a.wav", [100] * 40)

    assert await stream_audio.async_prepare_audio_payload(
        path, display_text=DisplayText(text="x"), actions=Actions(expressions=[2])
    ) == stream_audio.prepare_audio_payload(
        path, display_text=DisplayText(text="x"), actions=Actions(expressions=[2])
    )
    silent = await stream_audio.async_prepare_audio_payload(None)
    assert silent["audio"] is None


def test_buffer_is_bounded_and_warns_once_per_turn(monkeypatch):
    warnings = Recorder()
    monkeypatch.setattr(audio_buffer.logger, "warning", warnings)
    buffer = AudioBuffer(max_samples=4)

    buffer.append_float32([1, 2, 3])
    buffer.append_float32([4, 5, 6])
    buffer.append_float32([7])

    assert len(buffer) == 4
    assert len(warnings.calls) == 1
    np.testing.assert_allclose(buffer.consume(), [1, 2, 3, 4])

    buffer.append_float32([1, 2, 3, 4, 5])
    assert len(warnings.calls) == 2
    buffer.clear()
    assert len(buffer) == 0


def test_default_buffer_holds_five_minutes():
    buffer = AudioBuffer()
    buffer.append_float32(np.zeros(audio_buffer.DEFAULT_MAX_SAMPLES + 1))

    assert len(buffer) == 16000 * 300


def test_buffer_basics():
    buffer = AudioBuffer()
    buffer.append_float32([])
    assert buffer.consume().size == 0

    samples = np.array([[0.5], [0.25]], dtype=np.float32)
    buffer.append_float32(samples)
    samples[0] = 0  # the buffer holds its own copy
    np.testing.assert_allclose(buffer.consume(), [0.5, 0.25])

    buffer.append_int16_bytes(np.array([16384], dtype=np.int16).tobytes())
    np.testing.assert_allclose(buffer.consume(), [0.5])
    with pytest.raises(ValueError, match="even"):
        buffer.append_int16_bytes(b"x")
