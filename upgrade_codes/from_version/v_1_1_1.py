import copy
from pathlib import Path

from upgrade_codes.upgrade_core.file_utils import dump_yaml, load_mapping, plain_load

DEPRECATED_MODELS = frozenset(
    {
        "other_unit_90001",
        "player_unit_00003",
        "mashiro",
        "shizuku-local",
        "shizuku",
    }
)
MAO_PRO_URL = "/live2d-models/mao_pro/runtime/mao_pro.model3.json"
CHARACTER_FIELDS = (
    "avatar",
    "character_name",
    "conf_name",
    "conf_uid",
    "live2d_model_name",
)


class to_v_1_2_1:
    def __init__(self, conf_yaml_path, language):
        """
        :param conf_yaml_path: path to conf.yaml that should be upgraded
        :param language: language of the configuration ("zh" or "en")
        """
        self.conf_yaml_path = conf_yaml_path
        self.language = language

        # Configuration migration mapping table (language-specific)
        shared = {
            "shizuku.png": "mao.png",
            "Shizuku": "Mao",
            "shizuku-local": "mao_pro",
            "shizuku-local-001": "mao_pro_001",
            "distil-medium.en": "large-v3-turbo",
            "v1.1.1": "v1.2.1",
            "v1.2.0": "v1.2.1",
        }
        self.migration_map = {"zh": {**shared, "en": "zh"}, "en": shared}

    def upgrade_models(self, old_model_list: list) -> list:
        """Return the upgraded model_dict.json entries.

        Deprecated entries are dropped only when their model file is gone.
        """
        new_models = []
        for model in old_model_list:
            name = model.get("name")
            if name in DEPRECATED_MODELS and not self._model_file_exists(model):
                continue

            upgraded = copy.deepcopy(model)
            if name == "mao_pro" and upgraded.get("url") != MAO_PRO_URL:
                upgraded["url"] = MAO_PRO_URL
                upgraded["kScale"] = 0.5
            new_models.append(upgraded)
        return new_models

    @staticmethod
    def _model_file_exists(model: dict) -> bool:
        url = model.get("url")
        return isinstance(url, str) and Path(url.lstrip("/")).is_file()

    def upgraded_config(self):
        """Return the migrated conf.yaml text and the data it must contain.

        Comments, quoting and keys the migration does not know are preserved.
        """
        data, text = load_mapping(self.conf_yaml_path)
        expected = plain_load(text)
        self._migrate(data)
        self._migrate(expected)
        return dump_yaml(data), expected

    def _migrate(self, data: dict) -> None:
        system_config = data.get("system_config")
        if isinstance(system_config, dict):
            self._set(system_config, "conf_version", "v1.2.1")

        character = data.get("character_config")
        if not isinstance(character, dict):
            return
        vad_config = character.get("vad_config")
        if isinstance(vad_config, dict) and vad_config.get("vad_model") == "silero_vad":
            vad_config["vad_model"] = None

        for field in CHARACTER_FIELDS:
            self._migrate_field(character, field)

        asr_config = character.get("asr_config")
        if isinstance(asr_config, dict):
            whisper = asr_config.get("faster_whisper")
            if isinstance(whisper, dict):
                self._migrate_field(whisper, "model_path")
                if self.language == "zh":
                    self._migrate_field(whisper, "language")

    @staticmethod
    def _set(section: dict, field: str, value: str) -> None:
        current = section.get(field)
        # Keep the quoting style of the value being replaced.
        section[field] = type(current)(value) if isinstance(current, str) else value

    def _migrate_field(self, section: dict, field: str) -> None:
        current = section.get(field)
        replacements = self.migration_map.get(self.language, {})
        if isinstance(current, str) and current in replacements:
            self._set(section, field, replacements[current])
