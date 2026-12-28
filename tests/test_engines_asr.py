"""Speech recognition engines against stand-ins for their vendor SDKs."""

import asyncio
import io
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.open_llm_vtuber.asr.asr_factory import ASRFactory
from src.open_llm_vtuber.asr.asr_interface import ASRInterface
from tests.test_engines_helpers import Recorder, fake_module, install_modules, load


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


class _Echo(ASRInterface):
    def transcribe_np(self, audio):
        self.received = audio
        self.thread = threading.current_thread()
        return "heard"


async def test_base_class_converts_and_transcribes_off_the_event_loop():
    engine = _Echo()

    assert await engine.async_transcribe_np(np.zeros(4, dtype=np.int16)) == "heard"

    assert engine.received.dtype == np.float32
    assert engine.thread is not threading.current_thread()
    audio = np.zeros(4, dtype=np.float32)
    await engine.async_transcribe_np(audio)
    assert engine.received is audio


def test_base_class_has_no_transcription_of_its_own():
    with pytest.raises(NotImplementedError):
        ASRInterface.transcribe_np(_Echo(), np.zeros(1))


def test_audio_is_written_as_clipped_mono_wav(tmp_path):
    path = str(tmp_path / "audio.wav")

    _Echo().nparray_to_audio_file(np.array([-2.0, 0.0, 2.0]), 8000, path)

    with wave.open(path) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (
            1,
            2,
            8000,
        )
        samples = np.frombuffer(wav.readframes(3), dtype=np.int16)
    assert samples.tolist() == [-32767, 0, 32767]


# --- Factory ---------------------------------------------------------------


@pytest.mark.parametrize(
    "system, module, given, expected",
    [
        (
            "faster_whisper",
            "faster_whisper_asr",
            {"model_path": "tiny", "language": "en", "other": 1},
            {
                "model_path": "tiny",
                "download_root": None,
                "language": "en",
                "device": None,
                "compute_type": None,
                "prompt": None,
            },
        ),
        ("whisper_cpp", "whisper_cpp_asr", {"model_name": "a"}, {"model_name": "a"}),
        ("whisper", "openai_whisper_asr", {"name": "a"}, {"name": "a"}),
        (
            "fun_asr",
            "fun_asr",
            {"model_name": "m", "disable_update": False},
            {
                "model_name": "m",
                "vad_model": None,
                "punc_model": None,
                "ncpu": None,
                "hub": None,
                "device": None,
                "language": None,
                "use_itn": None,
                "disable_update": False,
            },
        ),
        (
            "azure_asr",
            "azure_asr",
            {"api_key": "k", "region": "r"},
            {
                "subscription_key": "k",
                "region": "r",
                "languages": ["en-US", "zh-CN"],
            },
        ),
        (
            "groq_whisper_asr",
            "groq_whisper_asr",
            {"api_key": "k", "model": "m", "lang": "en"},
            {"api_key": "k", "model": "m", "lang": "en"},
        ),
        ("sherpa_onnx_asr", "sherpa_onnx_asr", {"tokens": "t"}, {"tokens": "t"}),
    ],
)
def test_factory_passes_settings_to_the_selected_engine(
    monkeypatch, system, module, given, expected
):
    engine = Recorder(result="engine")
    name = f"src.open_llm_vtuber.asr.{module}"
    install_modules(monkeypatch, {name: fake_module(name, VoiceRecognition=engine)})

    assert ASRFactory.get_asr_system(system, **given) == "engine"
    assert engine.kwargs == expected


def test_factory_disables_funasr_update_checks_by_default(monkeypatch):
    engine = Recorder()
    name = "src.open_llm_vtuber.asr.fun_asr"
    install_modules(monkeypatch, {name: fake_module(name, VoiceRecognition=engine)})

    ASRFactory.get_asr_system("fun_asr")

    assert engine.kwargs["disable_update"] is True


def test_factory_rejects_unknown_systems():
    with pytest.raises(ValueError, match="Unknown ASR system"):
        ASRFactory.get_asr_system("nope")


# --- Whisper family ---------------------------------------------------------


@pytest.mark.parametrize("prompt", [None, "names: Mao"])
def test_faster_whisper_joins_segments(monkeypatch, prompt):
    segments = [SimpleNamespace(text="Hel"), SimpleNamespace(text="lo")]
    model = SimpleNamespace(transcribe=Recorder(result=(segments, None)))
    factory = Recorder(result=model)
    module = load(
        monkeypatch,
        "asr.faster_whisper_asr",
        {"faster_whisper": fake_module("faster_whisper", WhisperModel=factory)},
    )
    engine = module.VoiceRecognition(model_path="tiny", language="", prompt=prompt)

    assert engine.transcribe_np(np.zeros(2)) == "Hello"
    assert factory.kwargs["model_size_or_path"] == "tiny"
    assert model.transcribe.kwargs["language"] is None
    assert model.transcribe.kwargs.get("initial_prompt") == prompt
    assert model.transcribe.kwargs["beam_size"] == 5

    model.transcribe.result = ([], None)
    assert engine.transcribe_np(np.zeros(2)) == ""


@pytest.mark.parametrize("prompt", [None, "hint"])
def test_openai_whisper_returns_text(monkeypatch, prompt):
    model = SimpleNamespace(transcribe=Recorder(result={"text": "hi"}))
    loader = Recorder(result=model)
    module = load(
        monkeypatch,
        "asr.openai_whisper_asr",
        {"whisper": fake_module("whisper", load_model=loader)},
    )
    engine = module.VoiceRecognition(name="tiny", prompt=prompt)

    assert engine.transcribe_np(np.zeros(2)) == "hi"
    assert loader.kwargs == {"name": "tiny", "device": "cpu", "download_root": None}
    assert model.transcribe.kwargs.get("initial_prompt") == prompt


@pytest.mark.parametrize("prompt", [None, "hint"])
def test_whisper_cpp_concatenates_segments(monkeypatch, prompt):
    segments = [SimpleNamespace(text="a"), SimpleNamespace(text="b")]
    model = SimpleNamespace(transcribe=Recorder(result=segments))
    factory = Recorder(result=model)
    module = load(
        monkeypatch,
        "asr.whisper_cpp_asr",
        {
            "pywhispercpp": fake_module("pywhispercpp"),
            "pywhispercpp.model": fake_module("pywhispercpp.model", Model=factory),
        },
    )
    engine = module.VoiceRecognition(model_name="tiny", model_dir="d", prompt=prompt)

    assert engine.transcribe_np(np.zeros(2)) == "ab"
    assert factory.kwargs["models_dir"] == "d"
    assert model.transcribe.kwargs.get("initial_prompt") == prompt


def test_groq_uploads_a_wav_of_the_audio(monkeypatch):
    create = Recorder(result="transcript")
    client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create))
    )
    factory = Recorder(result=client)
    module = load(
        monkeypatch,
        "asr.groq_whisper_asr",
        {"groq": fake_module("groq", Groq=factory)},
    )
    engine = module.VoiceRecognition(api_key="key", model="m", lang="en")

    assert engine.transcribe_np(np.array([0.0, 1.5])) == "transcript"

    assert factory.kwargs == {"api_key": "key"}
    name, data = create.kwargs["file"]
    assert name == "audio.wav"
    with wave.open(io.BytesIO(data)) as wav:
        assert wav.getframerate() == 16000
        assert np.frombuffer(wav.readframes(2), np.int16).tolist() == [0, 32767]
    assert create.kwargs["model"] == "m"
    assert create.kwargs["language"] == "en"


# --- FunASR -----------------------------------------------------------------


def _fun_asr(monkeypatch, snapshot_download=None, results=None):
    model = SimpleNamespace(generate=Recorder(result=results))
    auto_model = Recorder(result=model)
    modules = {"funasr": fake_module("funasr", AutoModel=auto_model)}
    if snapshot_download is None:
        modules["modelscope.hub.snapshot_download"] = None
    else:
        modules |= {
            "modelscope": fake_module("modelscope"),
            "modelscope.hub": fake_module("modelscope.hub"),
            "modelscope.hub.snapshot_download": fake_module(
                "modelscope.hub.snapshot_download",
                snapshot_download=snapshot_download,
            ),
        }
    module = load(monkeypatch, "asr.fun_asr", modules)
    return module, auto_model, model


def test_fun_asr_uses_model_ids_when_modelscope_is_missing(monkeypatch):
    module, auto_model, _ = _fun_asr(monkeypatch)

    module.VoiceRecognition(
        model_name="paraformer-zh", vad_model="", punc_model="ct-punc"
    )

    assert module.MODEL_SCOPE_DOWNLOAD_AVAILABLE is False
    assert auto_model.kwargs["model"].startswith("iic/speech_paraformer-large")
    assert auto_model.kwargs["vad_model"] is None
    assert auto_model.kwargs["punc_model"].startswith("iic/punc_ct-transformer")
    assert auto_model.kwargs["disable_update"] is True


def test_fun_asr_prefers_cached_models_and_survives_lookup_errors(
    monkeypatch, tmp_path
):
    def snapshot_download(model_id, local_files_only):
        assert local_files_only is True
        if model_id == "cached":
            return str(tmp_path)
        if model_id == "gone":
            return str(tmp_path / "missing")
        if model_id == "absent":
            raise ValueError("not cached")
        raise OSError("disk trouble")

    module, auto_model, _ = _fun_asr(monkeypatch, snapshot_download)

    module.VoiceRecognition(model_name="cached", vad_model="gone", punc_model="absent")
    assert auto_model.kwargs["model"] == str(tmp_path)
    assert auto_model.kwargs["vad_model"] == "gone"
    assert auto_model.kwargs["punc_model"] == "absent"

    engine = module.VoiceRecognition(model_name="broken", vad_model=None, punc_model="")
    assert auto_model.kwargs["model"] == "broken"
    assert engine._get_final_model_input(None) is None


def test_fun_asr_strips_tags_and_handles_no_result(monkeypatch):
    text = "<|zh|><|NEUTRAL|> hello < | en | > world "
    module, _, model = _fun_asr(monkeypatch, results=[{"text": text}])
    engine = module.VoiceRecognition(language="zh", use_itn=True)

    assert engine.transcribe_np(np.zeros(2, dtype=np.float32)) == "hello  world"
    assert model.generate.kwargs["language"] == "zh"
    assert model.generate.kwargs["use_itn"] is True

    model.generate.result = []
    assert engine.transcribe_np(np.zeros(2, dtype=np.float32)) == ""


# --- Sherpa ONNX ------------------------------------------------------------


class _Stream:
    def __init__(self) -> None:
        self.result = SimpleNamespace(text="")

    def accept_waveform(self, sample_rate, audio):
        self.sample_rate = sample_rate


class _Recognizer:
    def __init__(self, kind, kwargs) -> None:
        self.kind = kind
        self.kwargs = kwargs

    def create_stream(self):
        return _Stream()

    def decode_streams(self, streams):
        streams[0].result.text = f"{self.kind}@{streams[0].sample_rate}"


class _OfflineRecognizer:
    def __getattr__(self, name):
        return lambda **kwargs: _Recognizer(name.removeprefix("from_"), kwargs)


@pytest.fixture
def sherpa(monkeypatch):
    providers = ["CPUExecutionProvider"]
    module = load(
        monkeypatch,
        "asr.sherpa_onnx_asr",
        {
            "sherpa_onnx": fake_module(
                "sherpa_onnx", OfflineRecognizer=_OfflineRecognizer()
            ),
            "onnxruntime": fake_module(
                "onnxruntime", get_available_providers=lambda: providers
            ),
        },
    )
    module.providers = providers
    return module


@pytest.mark.parametrize(
    "model_type, path_arguments",
    [
        ("transducer", {"encoder": "encoder", "joiner": "joiner"}),
        ("paraformer", {"paraformer": "paraformer"}),
        ("nemo_ctc", {"nemo_ctc": "model"}),
        ("wenet_ctc", {"wenet_ctc": "model"}),
        ("whisper", {"whisper_encoder": "encoder", "whisper_decoder": "decoder"}),
        ("tdnn_ctc", {"tdnn_model": "model"}),
        ("fire_red_asr", {"fire_red_asr_encoder": "encoder"}),
    ],
)
def test_sherpa_builds_and_uses_each_model_type(sherpa, model_type, path_arguments):
    arguments = {name: name for name in path_arguments}

    engine = sherpa.VoiceRecognition(
        model_type=model_type, tokens="tokens", sample_rate=8000, **arguments
    )

    assert engine.recognizer.kind == model_type
    for name, parameter in path_arguments.items():
        assert engine.recognizer.kwargs[parameter] == name
    assert engine.recognizer.kwargs["tokens"] == "tokens"
    assert engine.transcribe_np(np.zeros(4)) == f"{model_type}@8000"


def test_sherpa_rejects_unknown_model_types(sherpa):
    with pytest.raises(ValueError, match="Invalid model type"):
        sherpa.VoiceRecognition(model_type="other")


@pytest.mark.parametrize(
    "available, expected",
    [(["CPUExecutionProvider"], "cpu"), (["CUDAExecutionProvider"], "cuda")],
)
def test_sherpa_uses_cuda_only_when_available(sherpa, available, expected):
    sherpa.providers[:] = available

    engine = sherpa.VoiceRecognition(model_type="paraformer", provider="cuda")

    assert engine.recognizer.kwargs["provider"] == expected


def _sense_voice_path() -> str:
    return "./models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx"


def _create_model(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(b"model")


def test_sense_voice_uses_an_existing_model(sherpa):
    _create_model("model.onnx")

    engine = sherpa.VoiceRecognition(
        model_type="sense_voice", sense_voice="model.onnx", use_itn=False
    )

    assert engine.recognizer.kwargs["model"] == "model.onnx"
    assert engine.recognizer.kwargs["use_itn"] is False


@pytest.mark.parametrize("local_archive", [True, False])
def test_sense_voice_downloads_the_default_model(sherpa, monkeypatch, local_archive):
    path = _sense_voice_path()

    def extract_local(url, output_dir):
        if not local_archive:
            return None
        _create_model(path)
        return Path(path).parent

    download = Recorder()

    def fetch(url, output_dir):
        download(url, output_dir)
        _create_model(path)

    monkeypatch.setattr(sherpa, "check_and_extract_local_file", extract_local)
    monkeypatch.setattr(sherpa, "download_and_extract", fetch)

    engine = sherpa.VoiceRecognition(model_type="sense_voice", sense_voice=path)

    assert engine.recognizer.kind == "sense_voice"
    assert bool(download.calls) is not local_archive


@pytest.mark.parametrize("path", [None, "elsewhere/model.onnx"])
def test_sense_voice_reports_a_missing_custom_model(sherpa, path):
    with pytest.raises(FileNotFoundError, match="SenseVoice model is missing"):
        sherpa.VoiceRecognition(model_type="sense_voice", sense_voice=path)


def test_sense_voice_fails_clearly_if_download_lacks_the_model(sherpa, monkeypatch):
    monkeypatch.setattr(sherpa, "check_and_extract_local_file", lambda *a: "dir")

    with pytest.raises(FileNotFoundError, match="delete the folder"):
        sherpa.VoiceRecognition(
            model_type="sense_voice", sense_voice=_sense_voice_path()
        )


# --- Azure ------------------------------------------------------------------


class _Signal:
    def __init__(self) -> None:
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def fire(self, event=None):
        for callback in self.callbacks:
            callback(event)


class _AzureSDK:
    """Just enough of the Speech SDK to replay a recognition session."""

    def __init__(self) -> None:
        self.utterances: list[tuple[str, str]] = []
        self.ending = "stopped"
        self.recognizers = []
        self.properties = {}
        self.config_error = None
        sdk = self

        class SpeechConfig:
            def __init__(self, subscription, region):
                if sdk.config_error:
                    raise sdk.config_error
                self.subscription, self.region = subscription, region

            def set_property(self, key, value):
                sdk.properties[key] = value

        class AudioConfig:
            def __init__(self, filename):
                self.filename = filename

        class SpeechRecognizer:
            def __init__(self, speech_config, audio_config):
                self.path = audio_config.filename
                self.recognized = _Signal()
                self.canceled = _Signal()
                self.session_stopped = _Signal()
                self.stopped = False
                sdk.recognizers.append(self)

            def start_continuous_recognition(self):
                with wave.open(self.path) as wav:
                    self.frames = wav.getnframes()
                for reason, text in sdk.utterances:
                    result = SimpleNamespace(
                        reason=reason, text=text, properties={"lang": "en-US"}
                    )
                    self.recognized.fire(SimpleNamespace(result=result))
                if sdk.ending == "stopped":
                    self.session_stopped.fire()
                elif sdk.ending in ("end_of_stream", "error"):
                    details = SimpleNamespace(
                        reason="Error" if sdk.ending == "error" else "EndOfStream",
                        error_details="bad key",
                    )
                    self.canceled.fire(SimpleNamespace(cancellation_details=details))

            def stop_continuous_recognition(self):
                self.stopped = True

        self.module = fake_module(
            "azure.cognitiveservices.speech",
            SpeechConfig=SpeechConfig,
            AudioConfig=AudioConfig,
            SpeechRecognizer=SpeechRecognizer,
            ResultReason=SimpleNamespace(RecognizedSpeech="speech"),
            CancellationReason=SimpleNamespace(Error="Error"),
            PropertyId=SimpleNamespace(
                SpeechServiceConnection_AutoDetectSourceLanguages="languages",
                SpeechServiceConnection_AutoDetectSourceLanguageResult="lang",
            ),
        )


@pytest.fixture
def azure(monkeypatch):
    sdk = _AzureSDK()
    monkeypatch.delenv("AZURE_API_Key", raising=False)
    monkeypatch.delenv("AZURE_REGION", raising=False)
    speech = sdk.module
    services = fake_module("azure.cognitiveservices", speech=speech)
    sdk.engine_module = load(
        monkeypatch,
        "asr.azure_asr",
        {
            "azure": fake_module("azure", cognitiveservices=services),
            "azure.cognitiveservices": services,
            "azure.cognitiveservices.speech": speech,
        },
    )
    return sdk


def test_azure_requires_credentials(azure):
    with pytest.raises(ValueError, match="subscription_key and region"):
        azure.engine_module.VoiceRecognition()


def test_azure_reads_credentials_from_the_environment(azure, monkeypatch):
    monkeypatch.setenv("AZURE_API_Key", "env-key")
    monkeypatch.setenv("AZURE_REGION", "env-region")

    engine = azure.engine_module.VoiceRecognition()

    assert (engine.speech_config.subscription, engine.region) == (
        "env-key",
        "env-region",
    )
    assert azure.properties == {"languages": "en-US,zh-CN"}


def test_azure_reports_configuration_failures(azure):
    azure.config_error = RuntimeError("bad region")

    with pytest.raises(RuntimeError, match="bad region"):
        azure.engine_module.VoiceRecognition("key", "region")


def _azure_engine(azure):
    return azure.engine_module.VoiceRecognition("key", "region", ["ja-JP"])


def test_azure_returns_every_utterance_and_removes_the_temp_file(azure):
    azure.utterances = [
        ("speech", "Hello."),
        ("no_match", "ignored"),
        ("speech", ""),
        ("speech", "Bye."),
    ]

    assert _azure_engine(azure).transcribe_np(np.zeros(1600)) == "Hello. Bye."

    recognizer = azure.recognizers[0]
    assert recognizer.frames == 1600
    assert recognizer.stopped
    assert not Path(recognizer.path).exists()
    assert azure.properties == {"languages": "ja-JP"}


async def test_azure_async_transcription_runs_in_a_worker_thread(azure):
    azure.ending = "end_of_stream"
    azure.utterances = [("speech", "Hi.")]
    engine = _azure_engine(azure)

    assert await asyncio.wait_for(engine.async_transcribe_np(np.zeros(16)), 5) == "Hi."


def test_azure_skips_empty_audio(azure):
    assert _azure_engine(azure).transcribe_np(np.array([])) == ""
    assert azure.recognizers == []


def test_azure_raises_on_service_errors(azure):
    azure.ending = "error"

    with pytest.raises(RuntimeError, match="bad key"):
        _azure_engine(azure).transcribe_np(np.zeros(16))

    assert not Path(azure.recognizers[0].path).exists()


def test_azure_times_out_instead_of_hanging(azure, monkeypatch):
    azure.ending = "never"
    monkeypatch.setattr(azure.engine_module, "RECOGNITION_GRACE_SECONDS", 0)

    with pytest.raises(RuntimeError, match="timed out"):
        _azure_engine(azure).transcribe_np(np.zeros(16))

    assert azure.recognizers[0].stopped


def test_azure_survives_a_temp_file_it_cannot_remove(azure, monkeypatch):
    def refuse(path):
        raise PermissionError("locked")

    monkeypatch.setattr(azure.engine_module.os, "remove", refuse)

    assert _azure_engine(azure).transcribe_np(np.zeros(16)) == ""
