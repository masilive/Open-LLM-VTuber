"""The Voice Lab page: transcribe uploads and recordings, generate speech."""

import io
import wave

import pytest

from tests.support.harness import FAKE_TRANSCRIPT

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

pytestmark = pytest.mark.e2e


def _wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\x00\x10" * 8000)
    return buffer.getvalue()


@pytest.fixture
def voice_lab(page, server):
    page.goto(f"{server.url}/web-tool")
    expect(page.locator("#ttsStatus")).to_have_text("Connected to TTS service")
    return page


def _choose(page, data: bytes) -> None:
    page.locator("#audioFileInput").set_input_files(
        {"name": "clip.wav", "mimeType": "audio/wav", "buffer": data}
    )
    page.get_by_role("button", name="Upload audio").click()


def test_uploaded_audio_is_transcribed(voice_lab) -> None:
    _choose(voice_lab, _wav_bytes())

    expect(voice_lab.locator("#asrStatus")).to_have_text("Transcription complete!")
    expect(voice_lab.get_by_label("Transcription")).to_have_value(FAKE_TRANSCRIPT)


def test_upload_problems_are_explained(voice_lab) -> None:
    status = voice_lab.locator("#asrStatus")

    voice_lab.get_by_role("button", name="Upload audio").click()
    expect(status).to_have_text("Please select an audio file")

    _choose(voice_lab, b"definitely not audio")
    expect(status).to_contain_text("Error:")


def test_microphone_recording_is_transcribed(voice_lab) -> None:
    start = voice_lab.get_by_role("button", name="Start recording")
    stop = voice_lab.get_by_role("button", name="Stop")

    start.click()
    expect(voice_lab.locator("#asrStatus")).to_have_text("Recording...")
    expect(start).to_be_disabled()
    voice_lab.wait_for_timeout(700)
    stop.click()

    expect(voice_lab.get_by_label("Transcription")).to_have_value(FAKE_TRANSCRIPT)
    expect(start).to_be_enabled()


def test_text_is_turned_into_downloadable_speech(voice_lab) -> None:
    speak = voice_lab.get_by_role("button", name="Generate speech")
    status = voice_lab.locator("#ttsStatus")

    speak.click()
    expect(status).to_have_text("Please enter some text")

    voice_lab.get_by_label("Text to speak").fill("Hello there. How are you?")
    speak.click()

    expect(status).to_have_text("Audio generated successfully!", timeout=30_000)
    with voice_lab.expect_download() as download:
        voice_lab.get_by_role("button", name="Download audio").click()
    assert download.value.suggested_filename.endswith(".wav")
    with wave.open(str(download.value.path()), "rb") as audio:
        # Two sentences of 0.2 seconds each, joined by the page.
        assert audio.getnframes() == 2 * 3200


def test_server_side_speech_errors_reach_the_user(voice_lab) -> None:
    voice_lab.get_by_label("Text to speak").fill("a" * 5001)
    voice_lab.get_by_role("button", name="Generate speech").click()

    expect(voice_lab.locator("#ttsStatus")).to_contain_text("exceeds 5000 characters")
