"""Voice activity detection: state isolation, windowing and limits."""

import numpy as np
import pytest

from src.open_llm_vtuber.vad.vad_factory import VADFactory
from src.open_llm_vtuber.vad.vad_interface import VADInterface
from tests.test_engines_helpers import fake_module, install_modules, load

WINDOW = 512
PAUSE = b"<|PAUSE|>"
RESUME = b"<|RESUME|>"


class _Probability:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


class FakeSilero:
    """Calls a window speech when it is loud, and remembers what it saw."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def __call__(self, chunk, sample_rate):
        samples = chunk.numpy()
        self.seen.append(samples.copy())
        return _Probability(1.0 if np.abs(samples).max() > 0.01 else 0.0)


@pytest.fixture
def loaded(monkeypatch) -> list[FakeSilero]:
    """Install a fake silero_vad package and record every model it loads."""
    models: list[FakeSilero] = []

    def load_silero_vad() -> FakeSilero:
        models.append(FakeSilero())
        return models[-1]

    install_modules(
        monkeypatch,
        {"silero_vad": fake_module("silero_vad", load_silero_vad=load_silero_vad)},
    )
    return models


@pytest.fixture
def silero(monkeypatch, loaded):
    return load(monkeypatch, "vad.silero")


def _engine(silero, **overrides):
    settings = {
        "required_hits": 2,
        "required_misses": 3,
        "smoothing_window": 1,
        "db_threshold": 20,
    }
    return silero.VADEngine(**(settings | overrides))


def _speech(windows: int) -> list[float]:
    return [0.5] * (WINDOW * windows)


def _silence(windows: int) -> list[float]:
    return [0.0] * (WINDOW * windows)


def _pcm_length(windows: int) -> int:
    return windows * WINDOW * 2


def test_utterance_has_preroll_once_and_no_duplicated_first_frame(silero, loaded):
    """The window that starts speech appears exactly once in the audio."""
    engine = _engine(silero)

    events = list(engine.detect_speech(_silence(4) + _speech(40) + _silence(20)))

    assert events[:2] == [PAUSE, RESUME]
    assert len(events) == 3
    # 4 silent windows, the first speech window (a hit, not yet speech) and the
    # rest form the utterance: 4 + 40 speech + 3 misses to go inactive + 3 more.
    assert len(events[2]) == _pcm_length(4 + 40 + 6)


def test_partial_windows_are_carried_to_the_next_call(silero, loaded):
    """No samples are lost when a message does not fill a whole window."""
    engine = _engine(silero)
    audio = np.linspace(-0.001, 0.001, WINDOW * 10, dtype=np.float32)

    for start in range(0, len(audio), 800):
        assert list(engine.detect_speech(audio[start : start + 800].tolist())) == []

    np.testing.assert_allclose(np.concatenate(loaded[0].seen), audio)


def test_each_session_has_its_own_model_and_state(silero, loaded):
    """Audio from one client never reaches another client's detector."""
    base = _engine(silero)
    first, second = base.new_session(), base.new_session()

    assert list(first.detect_speech(_speech(40))) == [PAUSE]
    assert list(second.detect_speech(_silence(40))) == []
    events = list(first.detect_speech(_silence(20)))

    assert events[0] == RESUME
    assert set(events[1]) != {0}
    assert first.state is not second.state
    assert first.model is not second.model
    assert first.model is not base.model
    assert first.config == base.config
    # The base engine never processed anything.
    assert loaded[0].seen == []


def test_new_session_loads_its_model_lazily(silero, loaded):
    session = _engine(silero).new_session()

    assert len(loaded) == 1
    list(session.detect_speech(_silence(1)))
    assert len(loaded) == 2


def test_speech_that_resumes_stays_in_the_same_utterance(silero, loaded):
    engine = _engine(silero)

    assert list(engine.detect_speech(_speech(20))) == [PAUSE]
    # Go inactive, speak again long enough to become active, then stop.
    assert list(engine.detect_speech(_silence(4) + _speech(10))) == []
    assert engine.state.state == silero.State.ACTIVE
    # A short pause while active does not end the utterance.
    assert list(engine.detect_speech(_silence(1) + _speech(2))) == []
    events = list(engine.detect_speech(_silence(10)))

    assert events[0] == RESUME
    assert len(events[1]) > _pcm_length(36)


def test_a_single_loud_window_while_inactive_is_not_speech(silero, loaded):
    engine = _engine(silero)
    list(engine.detect_speech(_speech(40) + _silence(3)))
    assert engine.state.state == silero.State.INACTIVE

    assert list(engine.detect_speech(_speech(1))) == []
    events = list(engine.detect_speech(_silence(3)))

    assert events[0] == RESUME
    assert engine.state.state == silero.State.IDLE


def test_short_burst_is_dropped_and_not_prepended_to_the_next(silero, loaded):
    engine = _engine(silero)

    assert list(engine.detect_speech(_speech(5) + _silence(20))) == [PAUSE, RESUME]
    events = list(engine.detect_speech(_speech(40) + _silence(20)))

    # The 14 silent windows since the burst ended are the pre-roll; then comes
    # the new utterance, with nothing from the dropped burst.
    assert events[0] == PAUSE
    assert len(events[2]) == _pcm_length(14 + 40 + 6)


def test_endless_speech_is_cut_at_the_maximum_length(monkeypatch, silero, loaded):
    monkeypatch.setattr(silero, "MAX_UTTERANCE_SECONDS", 2)
    engine = _engine(silero)

    events = list(engine.detect_speech(_speech(70)))

    assert events[:2] == [PAUSE, RESUME]
    assert 64000 <= len(events[2]) < 64000 + _pcm_length(3)
    # Speech continuing afterwards starts a fresh utterance.
    assert PAUSE in events[3:]
    assert len(engine.state.bytes) < 64000


def test_quiet_audio_below_the_volume_threshold_is_ignored(silero, loaded):
    engine = _engine(silero, db_threshold=90)

    assert list(engine.detect_speech(_speech(40))) == []


def test_empty_input_yields_nothing(silero, loaded):
    assert list(_engine(silero).detect_speech([])) == []


def test_smaller_window_is_used_for_8khz(silero, loaded):
    assert _engine(silero, target_sr=8000).window_size_samples == 256


def test_decibels_of_silence_are_minus_infinity(silero):
    assert silero.StateMachine.calculate_db(np.zeros(8)) == -np.inf


def test_missing_silero_package_gives_an_actionable_error(monkeypatch):
    install_modules(monkeypatch, {"silero_vad": None})
    silero = load(monkeypatch, "vad.silero")

    with pytest.raises(ImportError, match="uv add silero-vad"):
        silero.VADEngine()


def test_factory_builds_silero_with_the_given_settings(silero):
    engine = VADFactory.get_vad_engine(
        "silero_vad",
        orig_sr=16000,
        target_sr=16000,
        prob_threshold=0.7,
        db_threshold=10,
        required_hits=4,
        required_misses=5,
        smoothing_window=6,
    )

    assert isinstance(engine, silero.VADEngine)
    assert engine.config.prob_threshold == 0.7
    assert engine.config.required_misses == 5
    assert engine.config.smoothing_window == 6


def test_factory_without_engine_or_with_unknown_engine():
    assert VADFactory.get_vad_engine(None) is None
    with pytest.raises(ValueError, match="Unknown VAD engine"):
        VADFactory.get_vad_engine("webrtc")


def test_stateless_engines_reuse_themselves_for_sessions():
    class Stateless(VADInterface):
        def detect_speech(self, audio_data):
            return [audio_data]

    engine = Stateless()

    assert engine.new_session() is engine
    assert engine.detect_speech(b"x") == [b"x"]
