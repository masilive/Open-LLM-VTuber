"""Engine configuration models: what validates and what is rejected."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.open_llm_vtuber.config_manager.agent import BasicMemoryAgentConfig
from src.open_llm_vtuber.config_manager.asr import ASRConfig, SherpaOnnxASRConfig
from src.open_llm_vtuber.config_manager.character import CharacterConfig
from src.open_llm_vtuber.config_manager.i18n import (
    Description,
    I18nMixin,
    MultiLingualString,
)
from src.open_llm_vtuber.config_manager.tts import TTSConfig
from src.open_llm_vtuber.config_manager.tts_preprocessor import TranslatorConfig
from src.open_llm_vtuber.config_manager.utils import read_yaml, validate_config
from src.open_llm_vtuber.config_manager.vad import VADConfig


TEMPLATES = Path(__file__).resolve().parents[1] / "config_templates"


@pytest.fixture(params=["conf.default.yaml", "conf.ZH.default.yaml"])
def template(request) -> dict:
    return read_yaml(str(TEMPLATES / request.param))


def test_shipped_templates_validate(template):
    assert validate_config(template).character_config.conf_uid


@pytest.mark.parametrize("given", ["omit", "empty"])
def test_character_name_defaults_to_the_configuration_name(template, given):
    character = template["character_config"]
    if given == "omit":
        character.pop("character_name", None)
    else:
        character["character_name"] = ""

    validated = CharacterConfig.model_validate(character)

    assert validated.character_name == character["conf_name"]


def test_explicit_character_name_is_kept(template):
    character = template["character_config"] | {"character_name": "Mao"}

    assert CharacterConfig.model_validate(character).character_name == "Mao"


def test_character_name_without_a_configuration_name_reports_that(template):
    character = template["character_config"] | {"character_name": ""}
    del character["conf_name"]

    with pytest.raises(ValidationError) as error:
        CharacterConfig.model_validate(character)

    assert [item["loc"] for item in error.value.errors()] == [("conf_name",)]


def test_persona_prompt_cannot_be_empty(template):
    character = template["character_config"] | {"persona_prompt": ""}

    with pytest.raises(ValidationError, match="Persona_prompt cannot be empty"):
        CharacterConfig.model_validate(character)


@pytest.mark.parametrize(
    "model, field, engine",
    [
        (ASRConfig, "asr_model", "whisper"),
        (ASRConfig, "asr_model", "sherpa_onnx_asr"),
        (TTSConfig, "tts_model", "edge_tts"),
        (TTSConfig, "tts_model", "gpt_sovits_tts"),
        (VADConfig, "vad_model", "silero_vad"),
    ],
)
def test_a_selected_engine_needs_its_settings(model, field, engine):
    with pytest.raises(ValidationError, match=f"'{engine}' section is missing"):
        model.model_validate({field: engine})


def test_vad_can_be_disabled():
    assert VADConfig.model_validate({"vad_model": None}).vad_model is None


@pytest.mark.parametrize("section", [{}, {"pyttsx3_tts": None}])
def test_pyttsx3_needs_no_settings(section):
    config = TTSConfig.model_validate({"tts_model": "pyttsx3_tts"} | section)

    assert config.pyttsx3_tts.model_dump() == {}


def test_gpt_sovits_accepts_the_template_key(template):
    section = template["character_config"]["tts_config"]["gpt_sovits_tts"]

    config = TTSConfig.model_validate(
        {"tts_model": "gpt_sovits_tts", "gpt_sovits": section}
    )

    assert config.gpt_sovits_tts.api_url == section["api_url"]


def test_windsurf_is_a_selectable_llm_provider():
    config = BasicMemoryAgentConfig(llm_provider="windsurf_llm")

    assert config.llm_provider == "windsurf_llm"


# --- Sherpa ONNX -------------------------------------------------------------


def test_sherpa_options_reach_the_engine_with_its_defaults():
    dumped = SherpaOnnxASRConfig(
        model_type="paraformer", paraformer="m", tokens="t"
    ).model_dump()

    assert dumped["hotwords_file"] == ""
    assert dumped["hotwords_score"] == 1.5
    assert dumped["whisper_task"] == "transcribe"
    assert dumped["whisper_tail_paddings"] == -1
    assert dumped["decoding_method"] == "greedy_search"
    assert (dumped["sample_rate"], dumped["feature_dim"]) == (16000, 80)


def test_sherpa_options_from_yaml_are_kept_and_nulls_become_empty():
    config = SherpaOnnxASRConfig(
        model_type="paraformer",
        paraformer="m",
        tokens="t",
        hotwords_file="hot.txt",
        modeling_unit=None,
        bpe_vocab=None,
        whisper_language=None,
        decoding_method="modified_beam_search",
        debug=True,
    )

    assert config.hotwords_file == "hot.txt"
    assert (config.modeling_unit, config.bpe_vocab, config.whisper_language) == (
        "",
        "",
        "",
    )
    assert config.decoding_method == "modified_beam_search"
    assert config.debug is True


SHERPA_REQUIRED = {
    "transducer": ["encoder", "decoder", "joiner"],
    "paraformer": ["paraformer"],
    "nemo_ctc": ["nemo_ctc"],
    "wenet_ctc": ["wenet_ctc"],
    "tdnn_ctc": ["tdnn_model"],
    "whisper": ["whisper_encoder", "whisper_decoder"],
    "sense_voice": ["sense_voice"],
    "fire_red_asr": ["fire_red_asr_encoder", "fire_red_asr_decoder"],
}


@pytest.mark.parametrize("model_type", SHERPA_REQUIRED)
def test_sherpa_requires_the_paths_of_its_model_type(model_type):
    paths = {name: "path" for name in SHERPA_REQUIRED[model_type]}
    base = {"model_type": model_type, "tokens": "t"}

    assert SherpaOnnxASRConfig(**base, **paths).model_type == model_type
    with pytest.raises(ValidationError, match="must be provided"):
        SherpaOnnxASRConfig(**base)


# --- Translator --------------------------------------------------------------


@pytest.mark.parametrize("provider", ["deeplx", "tencent"])
def test_enabled_translation_needs_provider_settings(provider):
    with pytest.raises(ValidationError, match="configuration must be provided"):
        TranslatorConfig(translate_audio=True, translate_provider=provider)

    disabled = TranslatorConfig(translate_audio=False, translate_provider=provider)
    assert disabled.translate_audio is False


def test_enabled_translation_with_settings_validates():
    config = TranslatorConfig(
        translate_audio=True,
        translate_provider="deeplx",
        deeplx={"deeplx_target_lang": "JA", "deeplx_api_endpoint": "http://e"},
    )

    assert config.deeplx.deeplx_target_lang == "JA"


# --- Descriptions ------------------------------------------------------------


class _Described(I18nMixin):
    value: int = 0

    DESCRIPTIONS = {
        "value": Description(
            en="A value", zh="值", notes=MultiLingualString(en="note", zh="注")
        ),
        "plain": Description.from_str("Plain"),
    }


def test_descriptions_are_looked_up_by_language():
    assert _Described.get_field_description("value", "zh") == "值"
    assert _Described.get_field_description("value", "fr") == "A value"
    assert _Described.get_field_notes("value", "zh") == "注"
    assert _Described.get_field_notes("plain") is None
    assert _Described.get_field_description("missing") is None
    assert _Described.get_field_notes("missing") is None


def test_descriptions_built_from_plain_text():
    description = Description.from_str("Text", notes="More")

    assert description.get_text("zh") == "Text"
    assert description.get_notes("en") == "More"


def test_field_options(monkeypatch):
    assert _Described.get_field_options("value") is None
    assert _Described.get_field_options("missing") is None

    monkeypatch.setitem(
        _Described.model_fields, "value", SimpleNamespace(options=[1, 2])
    )

    assert _Described.get_field_options("value") == [1, 2]
