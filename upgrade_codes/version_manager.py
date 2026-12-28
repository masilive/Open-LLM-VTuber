import json
from pathlib import Path

from packaging.version import parse as parse_version

from upgrade_codes.from_version.v_1_1_1 import to_v_1_2_1
from upgrade_codes.upgrade_core.constants import MODEL_DICT, USER_CONF, UPGRADE_TEXTS
from upgrade_codes.upgrade_core.file_utils import (
    ConfigError,
    backup_file,
    read_text,
    write_text_atomic,
    write_yaml_checked,
)


class VersionUpgradeManager:
    def __init__(self, language, logger):
        self.logger = logger
        self.language = language
        self.log_texts = UPGRADE_TEXTS.get(language, UPGRADE_TEXTS["en"])
        self.indent_spaces = 4
        self.user_config = USER_CONF

    def get_upgrade_mapping(self):
        """
        Define version upgrade tasks using version ranges.
        Each task maps a range [from_version, to_version) to a specific upgrade module.
        """
        return [
            {
                "from_range": (
                    "v1.1.1",
                    "v1.2.1",
                ),  # Inclusive lower bound, exclusive upper bound
                "from_version": "v1.1.1",
                "to_version": "v1.2.1",
                "module": to_v_1_2_1,
            },
            # Future upgrade example:
            # {
            #     "from_range": ("v1.2.1", "v1.3.0"),
            #     "from_version": "v1.2.1",
            #     "to_version": "v1.3.0",
            #     "module": to_v_1_3_0,
            # },
        ]

    def resolve_upgrade_task(self, current_version: str):
        """
        Determine which upgrade task applies to the given current_version.
        Returns a tuple of (from_version, to_version, module) if matched, else None.
        """
        parsed_current = parse_version(current_version.strip("v"))
        for task in self.get_upgrade_mapping():
            low = parse_version(task["from_range"][0].strip("v"))
            high = parse_version(task["from_range"][1].strip("v"))
            if low <= parsed_current < high:
                return task["from_version"], task["to_version"], task["module"]
        return None

    def upgrade(self, current_version: str) -> str:
        """
        Perform the upgrade process starting from current_version.
        If a matching version range is found, run the corresponding upgrade module.

        Returns:
            The resulting version, or current_version if nothing applies.

        Raises:
            ConfigError: If a file cannot be read or safely rewritten.
        """
        task = self.resolve_upgrade_task(current_version)
        if not task:
            self.logger.info(
                self.log_texts["no_upgrade_routine"].format(version=current_version)
            )
            return current_version

        _, to_version, module = task
        self.logger.info(
            self.log_texts["upgrading_path"].format(
                from_version=current_version, to_version=to_version
            )
        )
        migration = module(self.user_config, self.language)
        # Read everything before writing anything.
        config_text, expected = migration.upgraded_config()
        model_path = Path(MODEL_DICT)
        models = self._load_models(model_path)

        if models is not None:
            upgraded = migration.upgrade_models(models)
            if upgraded != models:
                backup_file(model_path)
                write_text_atomic(
                    model_path,
                    json.dumps(upgraded, indent=self.indent_spaces, ensure_ascii=False)
                    + "\n",
                )
        # conf.yaml carries the version, so it is written last.
        write_yaml_checked(self.user_config, config_text, expected)
        self.logger.info(
            self.log_texts["upgrade_success"].format(language=self.language)
        )
        return to_version

    def _load_models(self, model_path: Path) -> list | None:
        if not model_path.exists():
            self.logger.warning(self.log_texts["model_dict_not_found"])
            return None
        try:
            models = json.loads(read_text(model_path))
        except ValueError as e:
            raise ConfigError(
                self.log_texts["model_dict_read_error"].format(error=e)
            ) from e
        if not isinstance(models, list):
            self.logger.info(self.log_texts["already_latest"])
            return None
        return models
