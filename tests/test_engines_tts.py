"""Speech synthesis engines against stand-ins for their SDKs and servers."""

import json
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
import requests

from src.open_llm_vtuber.tts.tts_factory import TTSFactory
from src.open_llm_vtuber.tts.tts_interface import TTSInterface
from tests.test_engines_helpers import Recorder, fake_module, install_modules, load


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _cached(name: str) -> Path:
    return Path("cache") / name


# --- Base class --------------------------------------------------------------


class _Engine(TTSInterface):
    def generate_audio(self, text, file_name_no_ext=None):
        self.thread = threading.current_thread()
        return f"{text}:{file_name_no_ext}"


async def test_async_generation_runs_off_the_event_loop():
    engine = _Engine()

    assert await engine.async_generate_audio("hi", "n") == "hi:n"
    assert engine.thread is not threading.current_thread()


def test_base_class_has_no_synthesis_of_its_own():
    with pytest.raises(NotImplementedError):
        TTSInterface.generate_audio(_Engine(), "x")


def test_cache_file_names(tmp_path):
    engine = _Engine()

    assert Path(engine.generate_cache_file_name()) == _cached("temp.wav")
    assert Path(engine.generate_cache_file_name("a", "mp3")) == _cached("a.mp3")
    assert (tmp_path / "cache").is_dir()


@pytest.mark.parametrize("verbose", [True, False])
def test_remove_file(tmp_path, verbose):
    path = tmp_path / "f"
    path.write_bytes(b"x")
    engine = _Engine()

    engine.remove_file(str(path), verbose=verbose)
    assert not path.exists()
    # Removing it again, or a directory, only logs.
    engine.remove_file(str(path))
    engine.remove_file(str(tmp_path))
    engine.discard_partial_file(str(path))
    assert tmp_path.is_dir()


# --- Factory -----------------------------------------------------------------

FACTORY_CASES = {
    "azure_tts": ("azure_tts", "TTSEngine"),
    "bark_tts": ("bark_tts", "TTSEngine"),
    "edge_tts": ("edge_tts", "TTSEngine"),
    "pyttsx3_tts": ("pyttsx3_tts", "TTSEngine"),
    "cosyvoice_tts": ("cosyvoice_tts", "TTSEngine"),
    "cosyvoice2_tts": ("cosyvoice2_tts", "TTSEngine"),
    "melo_tts": ("melo_tts", "TTSEngine"),
    "x_tts": ("x_tts", "TTSEngine"),
    "gpt_sovits_tts": ("gpt_sovits_tts", "TTSEngine"),
    "siliconflow_tts": ("siliconflow_tts", "SiliconFlowTTS"),
    "coqui_tts": ("coqui_tts", "TTSEngine"),
    "fish_api_tts": ("fish_api_tts", "TTSEngine"),
    "minimax_tts": ("minimax_tts", "TTSEngine"),
    "sherpa_onnx_tts": ("sherpa_onnx_tts", "TTSEngine"),
    "openai_tts": ("openai_tts", "TTSEngine"),
    "spark_tts": ("spark_tts", "TTSEngine"),
    "elevenlabs_tts": ("elevenlabs_tts", "TTSEngine"),
    "cartesia_tts": ("cartesia_tts", "TTSEngine"),
    "piper_tts": ("piper_tts", "TTSEngine"),
}


@pytest.mark.parametrize("engine_type", FACTORY_CASES)
def test_factory_builds_each_engine_with_its_settings(monkeypatch, engine_type):
    module, class_name = FACTORY_CASES[engine_type]
    constructor = Recorder(result="engine")
    name = f"src.open_llm_vtuber.tts.{module}"
    install_modules(monkeypatch, {name: fake_module(name, **{class_name: constructor})})
    keys = "api_key api_url voice model_name model_path client_url speaker"
    settings = dict.fromkeys(keys.split(), "value")

    assert TTSFactory.get_tts_engine(engine_type, **settings) == "engine"

    passed = [*constructor.args, *constructor.kwargs.values()]
    if engine_type == "pyttsx3_tts":
        assert passed == []
    elif engine_type == "openai_tts":
        assert constructor.kwargs == {"voice": "value", "api_key": "value"}
    else:
        assert "value" in passed


def test_factory_leaves_openai_defaults_alone_when_unset(monkeypatch):
    constructor = Recorder()
    name = "src.open_llm_vtuber.tts.openai_tts"
    install_modules(monkeypatch, {name: fake_module(name, TTSEngine=constructor)})

    TTSFactory.get_tts_engine("openai_tts", model=None, voice=None, base_url=None)

    assert constructor.kwargs == {}


def test_factory_rejects_unknown_engines():
    with pytest.raises(ValueError, match="Unknown TTS engine"):
        TTSFactory.get_tts_engine("nope")


# --- Azure -------------------------------------------------------------------


class _AzureSpeech:
    def __init__(self) -> None:
        self.reason = "completed"
        self.cancellation = SimpleNamespace(reason="Error", error_details="denied")
        self.ssml = []
        sdk = self

        class SpeechConfig:
            def __init__(self, subscription, region):
                self.subscription, self.region = subscription, region

        class SpeechSynthesizer:
            def __init__(self, speech_config, audio_config):
                self.filename = audio_config.filename

            def speak_ssml(self, ssml):
                sdk.ssml.append(ssml)
                Path(self.filename).write_bytes(b"audio")
                return SimpleNamespace(
                    reason=sdk.reason, cancellation_details=sdk.cancellation
                )

        self.module = fake_module(
            "azure.cognitiveservices.speech",
            SpeechConfig=SpeechConfig,
            SpeechSynthesizer=SpeechSynthesizer,
            audio=SimpleNamespace(
                AudioOutputConfig=lambda filename: SimpleNamespace(filename=filename)
            ),
            ResultReason=SimpleNamespace(
                SynthesizingAudioCompleted="completed", Canceled="canceled"
            ),
            CancellationReason=SimpleNamespace(Error="Error"),
        )


@pytest.fixture
def azure(monkeypatch):
    sdk = _AzureSpeech()
    services = fake_module("azure.cognitiveservices", speech=sdk.module)
    module = load(
        monkeypatch,
        "tts.azure_tts",
        {
            "azure": fake_module("azure", cognitiveservices=services),
            "azure.cognitiveservices": services,
            "azure.cognitiveservices.speech": sdk.module,
        },
    )
    sdk.engine = module.TTSEngine("key", "region", "en-US-'A&B'", pitch=5, rate=1.2)
    return sdk


def test_azure_ssml_escapes_text_and_attributes(azure):
    text = 'Tom & Jerry <3 "quoted" </voice>'

    result = azure.engine.generate_audio(f"  {text}  ", "out")

    assert Path(result) == _cached("out.wav")
    root = ElementTree.fromstring(azure.ssml[0])
    namespace = "{http://www.w3.org/2001/10/synthesis}"
    voice = root.find(f"{namespace}voice")
    prosody = voice.find(f"{namespace}prosody")
    assert voice.get("name") == "en-US-'A&B'"
    assert prosody.get("pitch") == "5%"
    assert prosody.get("rate") == "1.2"
    assert prosody.text == text
    assert list(prosody) == []


@pytest.mark.parametrize("text", ["", "   ", None])
def test_azure_ignores_empty_text(azure, text):
    assert azure.engine.generate_audio(text) is None
    assert azure.ssml == []


@pytest.mark.parametrize(
    "reason, cancellation",
    [("canceled", "Error"), ("canceled", "EndOfStream"), ("other", "Error")],
)
def test_azure_returns_none_and_no_file_on_failure(azure, reason, cancellation):
    azure.reason = reason
    azure.cancellation.reason = cancellation

    assert azure.engine.generate_audio("hello", "bad") is None
    assert not _cached("bad.wav").exists()


# --- Bark --------------------------------------------------------------------


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
def test_bark_synthesizes_to_wav(monkeypatch, system):
    preload = Recorder()
    generate = Recorder(result="samples")
    write = Recorder()
    bark = fake_module(
        "bark", SAMPLE_RATE=24000, generate_audio=generate, preload_models=preload
    )
    module = load(
        monkeypatch,
        "tts.bark_tts",
        {
            "bark": bark,
            "scipy.io.wavfile": fake_module("scipy.io.wavfile", write=write),
        },
    )
    monkeypatch.setattr(module.platform, "system", lambda: system)
    for variable in (
        "SUNO_ENABLE_MPS",
        "PYTORCH_ENABLE_MPS_FALLBACK",
        "SUNO_OFFLOAD_CPU",
    ):
        monkeypatch.setenv(variable, "unset")

    result = module.TTSEngine("voice").generate_audio("hi", "b")

    assert Path(result) == _cached("b.wav")
    assert len(preload.calls) == 1
    assert generate.kwargs == {"history_prompt": "voice"}
    assert write.kwargs == {"filename": result, "rate": 24000, "data": "samples"}
    enabled = module.os.environ["SUNO_ENABLE_MPS"] == "True"
    assert enabled is (system == "Darwin")


# --- Coqui -------------------------------------------------------------------


class _CoquiModel:
    speakers = None
    languages = ["en"]

    def __init__(self, model_name=None):
        self.model_name = model_name
        self.calls = []
        self.write = True

    def to(self, device):
        self.device = device
        return self

    def tts_to_file(self, **kwargs):
        self.calls.append(kwargs)
        if self.write:
            Path(kwargs["file_path"]).write_bytes(b"audio")

    def list_models(self):
        return ["a", "b"]


def _coqui(monkeypatch, factory, cuda=False):
    module = load(
        monkeypatch,
        "tts.coqui_tts",
        {
            "TTS": fake_module("TTS"),
            "TTS.api": fake_module("TTS.api", TTS=factory),
            "torch": fake_module(
                "torch", cuda=SimpleNamespace(is_available=lambda: cuda)
            ),
        },
    )
    return module.TTSEngine


@pytest.mark.parametrize("cuda, device", [(True, "cuda"), (False, "cpu")])
def test_coqui_picks_a_device(monkeypatch, cuda, device):
    engine = _coqui(monkeypatch, _CoquiModel, cuda)()

    assert engine.tts.device == device


def test_coqui_single_speaker(monkeypatch):
    engine = _coqui(monkeypatch, _CoquiModel)(model_name="m", device="mps")

    result = engine.generate_audio("hi", "c")

    assert engine.tts.model_name == "m"
    assert engine.tts.device == "mps"
    assert engine.tts.calls == [{"text": "hi", "file_path": result}]
    assert engine.get_speaker_info() == {"multi_speaker": False}
    assert engine.list_available_models() == ["a", "b"]


def test_coqui_multi_speaker_cloning(monkeypatch):
    class Multi(_CoquiModel):
        speakers = ["s1"]

    engine = _coqui(monkeypatch, Multi)(speaker_wav="ref.wav", language="fr")

    engine.generate_audio("hi")

    assert engine.tts.calls[0]["speaker_wav"] == "ref.wav"
    assert engine.tts.calls[0]["language"] == "fr"
    assert engine.get_speaker_info() == {
        "multi_speaker": True,
        "speakers": ["s1"],
        "languages": ["en"],
    }


def test_coqui_wraps_failures(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("no model")

    cls = _coqui(monkeypatch, broken)
    with pytest.raises(RuntimeError, match="initialize"):
        cls()
    with pytest.raises(RuntimeError, match="list available models"):
        cls.list_available_models()


def test_coqui_reports_missing_output_and_bad_speaker_data(monkeypatch):
    class Odd(_CoquiModel):
        @property
        def speakers(self):
            if getattr(self, "broken", False):
                raise OSError("corrupt")
            return ["s"]

    engine = _coqui(monkeypatch, Odd)()
    engine.tts.write = False
    with pytest.raises(RuntimeError, match="Failed to generate audio"):
        engine.generate_audio("hi", "nothing")

    engine.tts.broken = True
    with pytest.raises(RuntimeError, match="speaker information"):
        engine.get_speaker_info()


# --- Gradio based ------------------------------------------------------------


class _GradioClient:
    def __init__(self, url):
        self.url = url
        self.predict = Recorder(result="download.wav")


def _gradio():
    return {
        "gradio_client": fake_module(
            "gradio_client",
            Client=_GradioClient,
            file=lambda path: f"file:{path}",
            handle_file=lambda path: f"file:{path}",
        )
    }


@pytest.mark.parametrize("name", [None, "custom"])
@pytest.mark.parametrize(
    "module_name, extra", [("cosyvoice_tts", {}), ("cosyvoice2_tts", {"speed": 2.0})]
)
def test_cosyvoice_calls_the_gradio_endpoint(monkeypatch, module_name, extra, name):
    module = load(monkeypatch, f"tts.{module_name}", _gradio())
    engine = module.TTSEngine(client_url="http://host", seed=3, **extra)

    assert engine.generate_audio("hi", name) == "download.wav"

    sent = engine.client.predict.kwargs
    assert engine.client.url == "http://host"
    assert sent["tts_text"] == "hi"
    assert sent["seed"] == 3
    assert sent["prompt_wav_upload"].startswith("file:http")
    assert sent["api_name"] == "/generate_audio"
    assert sent.get("speed") == extra.get("speed")


@pytest.mark.parametrize("api_name", ["voice_clone", "voice_creation"])
def test_spark_moves_the_download_into_the_cache(monkeypatch, tmp_path, api_name):
    module = load(monkeypatch, "tts.spark_tts", _gradio())
    engine = module.TTSEngine(api_name=api_name, prompt_wav_upload="ref.wav")
    download = tmp_path / "download.wav"
    download.write_bytes(b"audio")
    engine.client.predict.result = str(download)

    result = engine.generate_audio("hi", "s")

    assert Path(result).read_bytes() == b"audio"
    assert not download.exists()
    assert engine.client.predict.kwargs["api_name"] == f"/{api_name}"


@pytest.mark.parametrize("api_name", ["voice_clone", "voice_creation", "unknown"])
def test_spark_returns_none_on_failure(monkeypatch, api_name):
    module = load(monkeypatch, "tts.spark_tts", _gradio())
    engine = module.TTSEngine(api_name=api_name)
    engine.client.predict.error = ConnectionError("down")

    assert engine.generate_audio("hi") is None


# --- Edge --------------------------------------------------------------------


def _edge(monkeypatch, error=None):
    class Communicate:
        def __init__(self, text, voice):
            self.text, self.voice = text, voice

        def save_sync(self, path):
            Path(path).write_text(f"{self.voice}:{self.text}", encoding="utf-8")
            if error:
                raise error

    module = load(
        monkeypatch,
        "tts.edge_tts",
        {"edge_tts": fake_module("edge_tts", Communicate=Communicate)},
    )
    return module.TTSEngine("v")


def test_edge_saves_the_audio(monkeypatch):
    result = _edge(monkeypatch).generate_audio("hi", "e")

    assert Path(result).read_text(encoding="utf-8") == "v:hi"


def test_edge_removes_partial_output(monkeypatch):
    assert _edge(monkeypatch, OSError("blocked")).generate_audio("hi", "e") is None
    assert not _cached("e.mp3").exists()


# --- Fish Audio --------------------------------------------------------------


def _fish(monkeypatch, chunks):
    sessions = []

    class Session:
        def __init__(self, apikey, base_url):
            self.apikey, self.base_url = apikey, base_url
            sessions.append(self)

        def tts(self, request):
            self.request = request
            for chunk in chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

    module = load(
        monkeypatch,
        "tts.fish_api_tts",
        {
            "fish_audio_sdk": fake_module(
                "fish_audio_sdk",
                Session=Session,
                TTSRequest=lambda **kwargs: kwargs,
            )
        },
    )
    return module, sessions


def test_fish_streams_audio_without_logging_the_key(monkeypatch):
    messages = []
    module, sessions = _fish(monkeypatch, [b"a", b"b"])
    sink = module.logger.add(messages.append, level="TRACE")

    try:
        engine = module.TTSEngine("super-secret", reference_id="r")
        result = engine.generate_audio("hi", "f")
    finally:
        module.logger.remove(sink)

    assert Path(result).read_bytes() == b"ab"
    assert sessions[0].apikey == "super-secret"
    assert sessions[0].request["reference_id"] == "r"
    assert messages and "super-secret" not in "".join(messages)


def test_fish_removes_partial_output(monkeypatch):
    module, _ = _fish(monkeypatch, [b"a", ConnectionError("cut")])

    assert module.TTSEngine("k").generate_audio("hi", "f") is None
    assert not _cached("f.wav").exists()


# --- HTTP servers ------------------------------------------------------------


class _HTTPResponse:
    def __init__(self, status=200, content=b"", lines=()):
        self.status_code = status
        self.content = content
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_lines(self):
        return iter(self.lines)


@pytest.mark.parametrize(
    "module_name, method", [("x_tts", "post"), ("gpt_sovits_tts", "get")]
)
def test_local_tts_servers(monkeypatch, module_name, method):
    module = load(monkeypatch, f"tts.{module_name}")
    call = Recorder(result=_HTTPResponse(content=b"audio"))
    monkeypatch.setattr(module.requests, method, call)
    engine = module.TTSEngine(api_url="http://server")

    result = engine.generate_audio("[joy] hello", "h")

    assert Path(result).read_bytes() == b"audio"
    assert call.args == ("http://server",)
    assert call.kwargs["timeout"] == 120
    sent = call.kwargs.get("json") or call.kwargs["params"]
    assert sent["text"].endswith("hello")
    assert ("[joy]" in sent["text"]) is (module_name == "x_tts")

    call.result = _HTTPResponse(status=500)
    assert engine.generate_audio("x", "fail") is None
    assert not _cached("fail.wav").exists()


def _siliconflow(monkeypatch, api_url="http://sf"):
    module = load(monkeypatch, "tts.siliconflow_tts")
    post = Recorder(result=_HTTPResponse(content=b"mp3"))
    monkeypatch.setattr(module.requests, "post", post)
    engine = module.SiliconFlowTTS(
        api_url, "key", "model", "voice", 32000, "mp3", True, 1.0, 0
    )
    return module, engine, post


def test_siliconflow_saves_the_response(monkeypatch):
    module, engine, post = _siliconflow(monkeypatch)

    result = engine.generate_audio("hi", "sf")

    assert Path(result).read_bytes() == b"mp3"
    assert post.kwargs["timeout"] == module.REQUEST_TIMEOUT
    assert post.kwargs["json"]["voice"] == "voice"
    assert post.kwargs["headers"]["Authorization"] == "Bearer key"


@pytest.mark.parametrize(
    "response, error",
    [
        (_HTTPResponse(status=401), None),
        (_HTTPResponse(content=b""), None),
        (None, requests.Timeout("slow")),
    ],
    ids=["rejected", "empty", "timeout"],
)
def test_siliconflow_returns_none_on_failure(monkeypatch, response, error):
    _, engine, post = _siliconflow(monkeypatch)
    post.result, post.error = response, error

    assert engine.generate_audio("hi", "sf") is None
    assert not _cached("sf.mp3").exists()


def test_siliconflow_without_a_url(monkeypatch):
    _, engine, post = _siliconflow(monkeypatch, api_url=None)

    assert engine.generate_audio("hi") is None
    assert post.calls == []


def _minimax(monkeypatch, lines=(), status=200, pronunciation="", error=None):
    module = load(monkeypatch, "tts.minimax_tts")
    post = Recorder(result=_HTTPResponse(status=status, lines=lines), error=error)
    monkeypatch.setattr(module.requests, "post", post)
    engine = module.TTSEngine("group", "key", pronunciation_dict=pronunciation)
    return module, engine, post


def _event(payload) -> bytes:
    return b"data:" + json.dumps(payload).encode()


def test_minimax_joins_audio_events(monkeypatch):
    lines = [
        b"",
        _event({"data": {"audio": b"ab".hex()}}),
        _event({"data": {}}),
        _event({"trace": 1}),
        _event({"data": {"audio": "not hex"}}),
        b"data:{broken",
        _event({"data": {"audio": b"cd".hex()}}),
        _event({"data": {"audio": b"abcd".hex()}, "extra_info": {}}),
    ]
    module, engine, post = _minimax(monkeypatch, lines, pronunciation='{"tone": ["a"]}')

    result = engine.generate_audio("hi", "m")

    assert Path(result).read_bytes() == b"abcd"
    assert post.kwargs["timeout"] == module.REQUEST_TIMEOUT
    assert post.kwargs["params"] == {"GroupId": "group"}
    assert json.loads(post.kwargs["data"])["pronunciation_dict"] == {"tone": ["a"]}


@pytest.mark.parametrize("pronunciation", ["", "{not json"])
def test_minimax_defaults_the_pronunciation_dict(monkeypatch, pronunciation):
    _, engine, post = _minimax(monkeypatch, pronunciation=pronunciation)

    engine.generate_audio("hi")

    assert json.loads(post.kwargs["data"])["pronunciation_dict"] == {"tone": []}


@pytest.mark.parametrize(
    "arguments",
    [
        {"lines": [b'{"base_resp": {"status_code": 1004}}']},
        {"status": 500},
        {"error": requests.ConnectionError("down")},
    ],
    ids=["api-error-body", "http-error", "unreachable"],
)
def test_minimax_returns_none_instead_of_an_empty_file(monkeypatch, arguments):
    _, engine, _ = _minimax(monkeypatch, **arguments)

    assert engine.generate_audio("hi", "m") is None
    assert not _cached("m.mp3").exists()


# --- MeloTTS -----------------------------------------------------------------


def _melo(monkeypatch, failures=0, downloaded=True):
    remaining = [failures]

    class Model:
        def __init__(self, language, device):
            self.hps = SimpleNamespace(data=SimpleNamespace(spk2id={"EN-Default": 7}))

        def tts_to_file(self, text, speaker_id, path, speed):
            if remaining[0]:
                remaining[0] -= 1
                raise LookupError("resource not found")
            Path(path).write_text(f"{speaker_id}:{text}:{speed}", encoding="utf-8")

    download = Recorder(result=downloaded)
    install_modules(monkeypatch, {"nltk": fake_module("nltk", download=download)})
    module = load(
        monkeypatch,
        "tts.melo_tts",
        {"melo": fake_module("melo"), "melo.api": fake_module("melo.api", TTS=Model)},
    )
    return module.TTSEngine(speed=1.5), download


def test_melo_synthesizes(monkeypatch):
    engine, download = _melo(monkeypatch)

    assert Path(engine.generate_audio("hi", "me")).read_text() == "7:hi:1.5"
    assert download.calls == []


def test_melo_fetches_missing_data_once_without_weakening_tls(monkeypatch):
    import ssl

    verified = ssl._create_default_https_context
    engine, download = _melo(monkeypatch, failures=1)

    assert Path(engine.generate_audio("hi", "me")).exists()
    assert download.calls == [(("averaged_perceptron_tagger_eng",), {})]
    assert ssl._create_default_https_context is verified


def test_melo_fails_clearly_when_data_cannot_be_downloaded(monkeypatch):
    engine, download = _melo(monkeypatch, failures=5, downloaded=False)

    with pytest.raises(RuntimeError, match="nltk.downloader"):
        engine.generate_audio("hi")
    assert len(download.calls) == 1


def test_melo_does_not_loop_when_the_download_does_not_help(monkeypatch):
    engine, download = _melo(monkeypatch, failures=5)

    with pytest.raises(LookupError):
        engine.generate_audio("hi")
    assert len(download.calls) == 1


# --- OpenAI compatible -------------------------------------------------------


class _SpeechResponse:
    def __init__(self, error=None):
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def stream_to_file(self, path):
        Path(path).write_bytes(b"audio")
        if self.error:
            raise self.error


def _openai(monkeypatch, client_error=None, stream_error=None, **arguments):
    create = Recorder(result=_SpeechResponse(stream_error))
    client = SimpleNamespace(
        base_url="http://local",
        audio=SimpleNamespace(
            speech=SimpleNamespace(
                with_streaming_response=SimpleNamespace(create=create)
            )
        ),
    )
    factory = Recorder(result=client, error=client_error)
    module = load(
        monkeypatch, "tts.openai_tts", {"openai": fake_module("openai", OpenAI=factory)}
    )
    return module.TTSEngine(**arguments), factory, create


def test_openai_streams_to_the_cache(monkeypatch):
    engine, factory, create = _openai(monkeypatch, file_extension="WAV")

    result = engine.generate_audio("hi", "o", speed=1.5)

    assert Path(result) == _cached("o.wav")
    assert factory.kwargs["api_key"] == "not-needed"
    assert create.kwargs["model"] == "kokoro"
    assert create.kwargs["response_format"] == "wav"
    assert create.kwargs["speed"] == 1.5


def test_openai_falls_back_to_mp3_for_unsupported_formats(monkeypatch):
    engine, _, _ = _openai(monkeypatch, file_extension="flac")

    assert engine.file_extension == "mp3"


def test_openai_removes_partial_output(monkeypatch):
    engine, _, _ = _openai(monkeypatch, stream_error=ConnectionError("cut"))

    assert engine.generate_audio("hi", "o") is None
    assert not _cached("o.mp3").exists()


def test_openai_without_a_client(monkeypatch):
    engine, _, create = _openai(monkeypatch, client_error=ValueError("bad url"))

    assert engine.generate_audio("hi") is None
    assert create.calls == []


# --- ElevenLabs and Cartesia -------------------------------------------------


def _stream(chunks):
    for chunk in chunks:
        if isinstance(chunk, Exception):
            raise chunk
        yield chunk


def _elevenlabs(monkeypatch, chunks=(), error=None, **arguments):
    convert = Recorder(result=_stream(chunks))
    client = SimpleNamespace(text_to_speech=SimpleNamespace(convert=convert))
    factory = Recorder(result=client, error=error)
    module = load(
        monkeypatch,
        "tts.elevenlabs_tts",
        {
            "elevenlabs": fake_module("elevenlabs"),
            "elevenlabs.client": fake_module("elevenlabs.client", ElevenLabs=factory),
        },
    )
    return module.TTSEngine("key", "voice", **arguments), convert


@pytest.mark.parametrize("output_format", ["mp3_44100_128", "opus_48000"])
def test_elevenlabs_writes_compressed_audio_as_is(monkeypatch, output_format):
    engine, convert = _elevenlabs(
        monkeypatch, [b"ab", b"cd"], output_format=output_format
    )

    result = engine.generate_audio("hi", "el")

    assert Path(result) == _cached("el.mp3")
    assert Path(result).read_bytes() == b"abcd"
    assert convert.kwargs["output_format"] == output_format
    assert convert.kwargs["voice_settings"]["use_speaker_boost"] is True


def test_elevenlabs_wraps_raw_pcm_in_a_wav_header(monkeypatch):
    engine, _ = _elevenlabs(
        monkeypatch, [b"\x01\x00", b"\x02\x00"], output_format="pcm_22050"
    )

    result = engine.generate_audio("hi", "el")

    with wave.open(result) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (
            22050,
            1,
            2,
        )


def test_elevenlabs_raises_and_removes_partial_output(monkeypatch):
    engine, _ = _elevenlabs(monkeypatch, [b"ab", ConnectionError("cut")])

    with pytest.raises(ConnectionError):
        engine.generate_audio("hi", "el")
    assert not _cached("el.mp3").exists()


def test_elevenlabs_client_failure_propagates(monkeypatch):
    with pytest.raises(ValueError, match="bad key"):
        _elevenlabs(monkeypatch, error=ValueError("bad key"))


def _cartesia(monkeypatch, chunks=(), error=None, **arguments):
    synthesize = Recorder(result=_stream(chunks))
    client = SimpleNamespace(tts=SimpleNamespace(bytes=synthesize))
    factory = Recorder(result=client, error=error)
    module = load(
        monkeypatch,
        "tts.cartesia_tts",
        {
            "cartesia": fake_module(
                "cartesia",
                Cartesia=factory,
                OutputFormat_Mp3Params=dict,
                OutputFormat_WavParams=dict,
            )
        },
    )
    return module.TTSEngine("key", **arguments), synthesize


@pytest.mark.parametrize("output_format", ["wav", "mp3"])
def test_cartesia_writes_the_requested_format(monkeypatch, output_format):
    engine, synthesize = _cartesia(
        monkeypatch, [b"ab", b"cd"], output_format=output_format, emotion="happy"
    )

    result = engine.generate_audio("hi", "ca")

    assert Path(result) == _cached(f"ca.{output_format}")
    assert Path(result).read_bytes() == b"abcd"
    assert synthesize.kwargs["output_format"]["container"] == output_format
    assert synthesize.kwargs["generation_config"]["emotion"] == "happy"


def test_cartesia_raises_and_removes_partial_output(monkeypatch):
    engine, _ = _cartesia(monkeypatch, [b"ab", ConnectionError("cut")])

    with pytest.raises(ConnectionError):
        engine.generate_audio("hi", "ca")
    assert not _cached("ca.wav").exists()


def test_cartesia_client_failure_propagates(monkeypatch):
    with pytest.raises(ValueError, match="bad key"):
        _cartesia(monkeypatch, error=ValueError("bad key"))


def test_cartesia_explains_a_missing_package(monkeypatch):
    module = load(monkeypatch, "tts.cartesia_tts", {"cartesia": None})

    assert module.CARTESIA_AVAILABLE is False
    with pytest.raises(ImportError, match="cartesia is required"):
        module.TTSEngine("key")


# --- Piper -------------------------------------------------------------------


def _piper(monkeypatch, load_error=None, synthesis_error=None):
    class Voice:
        def synthesize_wav(self, text, wav_file, syn_config):
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b"\x00\x00" * len(text))
            if synthesis_error:
                raise synthesis_error

    loader = Recorder(result=Voice(), error=load_error)
    module = load(
        monkeypatch,
        "tts.piper_tts",
        {
            "piper": fake_module("piper", PiperVoice=SimpleNamespace(load=loader)),
            "piper.voice": fake_module("piper.voice", SynthesisConfig=dict),
        },
    )
    Path("voice.onnx").write_bytes(b"model")
    return module, loader


def test_piper_synthesizes(monkeypatch):
    module, loader = _piper(monkeypatch)
    engine = module.TTSEngine("voice.onnx", speaker_id=2, noise_w=0.5)

    result = engine.generate_audio("abc", "p")

    with wave.open(result) as wav:
        assert wav.getnframes() == 3
    assert engine.syn_config["speaker_id"] == 2
    assert engine.syn_config["noise_w_scale"] == 0.5
    assert loader.kwargs == {"use_cuda": False}


def test_piper_removes_partial_output(monkeypatch):
    module, _ = _piper(monkeypatch, synthesis_error=RuntimeError("bad"))

    assert module.TTSEngine("voice.onnx").generate_audio("abc", "p") is None
    assert not _cached("p.wav").exists()


def test_piper_requires_the_model_file(monkeypatch):
    module, _ = _piper(monkeypatch)

    with pytest.raises(FileNotFoundError, match="Model not found"):
        module.TTSEngine("missing.onnx")


def test_piper_load_failure_propagates(monkeypatch):
    module, _ = _piper(monkeypatch, load_error=ValueError("corrupt"))

    with pytest.raises(ValueError, match="corrupt"):
        module.TTSEngine("voice.onnx")


def test_piper_explains_a_missing_package(monkeypatch):
    module = load(monkeypatch, "tts.piper_tts", {"piper": None})

    with pytest.raises(ImportError, match="piper-tts is required"):
        module.TTSEngine()


# --- pyttsx3 -----------------------------------------------------------------


def test_pyttsx3_synthesizes_under_a_lock(monkeypatch):
    calls = []

    class SystemEngine:
        def save_to_file(self, text, filename):
            calls.append((text, filename, engine.lock.locked()))

        def runAndWait(self):
            calls.append(engine.lock.locked())

    module = load(
        monkeypatch,
        "tts.pyttsx3_tts",
        {"pyttsx3": fake_module("pyttsx3", init=SystemEngine)},
    )
    engine = module.TTSEngine()

    result = engine.generate_audio("hi", "py")

    assert Path(result) == _cached("py.aiff")
    assert calls == [("hi", result, True), True]


# --- Sherpa ONNX -------------------------------------------------------------


def _sherpa(monkeypatch, samples=(0.0, 0.5), valid=True, error=None):
    configs = {}

    def config(name):
        def build(**kwargs):
            # The real bindings reject None for any string argument.
            assert None not in kwargs.values(), kwargs
            configs[name] = kwargs
            return SimpleNamespace(validate=lambda: valid, **kwargs)

        return build

    class OfflineTts:
        def __init__(self, tts_config):
            pass

        def generate(self, text, sid, speed):
            if error:
                raise error
            return SimpleNamespace(samples=list(samples), sample_rate=8000)

    write = Recorder()
    module = load(
        monkeypatch,
        "tts.sherpa_onnx_tts",
        {
            "sherpa_onnx": fake_module(
                "sherpa_onnx",
                OfflineTtsConfig=config("tts"),
                OfflineTtsModelConfig=config("model"),
                OfflineTtsVitsModelConfig=config("vits"),
                OfflineTts=OfflineTts,
            ),
            "soundfile": fake_module("soundfile", write=write),
        },
    )
    return module, configs, write


def test_sherpa_accepts_unset_optional_paths(monkeypatch):
    module, configs, write = _sherpa(monkeypatch)
    engine = module.TTSEngine(
        "model.onnx",
        vits_lexicon=None,
        vits_tokens="tokens",
        vits_data_dir=None,
        vits_dict_dir=None,
        tts_rule_fsts=None,
    )

    result = engine.generate_audio("hi", "sh")

    assert Path(result) == _cached("sh.wav")
    assert configs["vits"]["lexicon"] == ""
    assert configs["vits"]["tokens"] == "tokens"
    assert configs["tts"]["rule_fsts"] == ""
    assert write.kwargs == {"samplerate": 8000, "subtype": "PCM_16"}


def test_sherpa_rejects_an_invalid_configuration(monkeypatch):
    module, _, _ = _sherpa(monkeypatch, valid=False)

    with pytest.raises(ValueError, match="sherpa-onnx TTS config"):
        module.TTSEngine("model.onnx")


@pytest.mark.parametrize(
    "arguments", [{"samples": ()}, {"error": RuntimeError("boom")}]
)
def test_sherpa_returns_none_on_failure(monkeypatch, arguments):
    module, _, write = _sherpa(monkeypatch, **arguments)

    assert module.TTSEngine("model.onnx").generate_audio("hi", "sh") is None
    assert write.calls == []
