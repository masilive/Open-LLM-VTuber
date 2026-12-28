import copy
import logging
import os
from pathlib import Path

from packaging import version

from upgrade_codes.upgrade_core.comment_sync import CommentSynchronizer
from upgrade_codes.upgrade_core.constants import (
    USER_CONF,
    BACKUP_CONF,
    TEXTS,
    ZH_DEFAULT_CONF,
    EN_DEFAULT_CONF,
    TEXTS_COMPARE,
)
from upgrade_codes.upgrade_core.file_utils import (
    backup_file,
    dump_yaml,
    load_mapping,
    plain_load,
    write_bytes_atomic,
    write_yaml_checked,
)
from upgrade_codes.version_manager import VersionUpgradeManager

FALLBACK_VERSION = "v1.1.1"


def merge_missing(user, default, path: str = "") -> list[str]:
    """Add keys that only the default has, never changing an existing value.

    Args:
        user: Mapping to complete in place.
        default: Mapping to take new keys from.
        path: Dotted path of these mappings, used to name added keys.

    Returns:
        Dotted paths of the added keys.
    """
    added = []
    for key, value in default.items():
        current_path = f"{path}.{key}" if path else str(key)
        if key not in user:
            user[key] = copy.deepcopy(value)
            comments = getattr(getattr(default, "ca", None), "items", {})
            if key in comments:
                user.ca.items[key] = copy.deepcopy(comments[key])
            added.append(current_path)
        elif isinstance(value, dict) and isinstance(user[key], dict):
            added.extend(merge_missing(user[key], value, current_path))
    return added


class ConfigSynchronizer:
    def __init__(self, lang="en", logger=logging.getLogger(__name__)):
        self.lang = lang
        self.texts = TEXTS[lang]
        self.default_path = ZH_DEFAULT_CONF if lang == "zh" else EN_DEFAULT_CONF
        self.user_path = USER_CONF
        self.backup_path = BACKUP_CONF
        self.texts_compare = TEXTS_COMPARE.get(lang, TEXTS_COMPARE["en"])
        self.logger = logger

    def sync_user_config(self) -> None:
        """
        Ensure the user configuration file exists and create a backup if necessary.
        If the user config file does not exist, copy the default config.
        """
        if not os.path.exists(self.user_path):
            self.logger.warning(self.texts["no_config"])
            self.logger.warning(self.texts["copy_default_config"])
            write_bytes_atomic(
                self.user_path,
                Path(self.default_path).read_bytes(),
                mode_from=self.default_path,
            )
            return

        self.backup_user_config()

    def update_user_config(self) -> bool:
        """
        Perform the actual update operations on the user configuration file:
        1. Upgrade version if needed
        2. Add new configuration fields
        3. Add comments for keys that have none

        Existing values, keys and comments are never removed or replaced.

        Returns:
            False if the update failed; the config is then left as it was
            before the failing step, and a backup exists.
        """
        try:
            self.backup_user_config()
            self._upgrade_version()
            self.merge_configs()
            self.report_extra_keys()
            self.sync_comments()
        except Exception as e:
            self.logger.error(self.texts["config_update_failed"].format(error=e))
            return False
        return True

    def backup_user_config(self) -> None:
        created = backup_file(self.user_path, latest=self.backup_path)
        if created:
            self.logger.info(
                self.texts["backup_user_config"].format(
                    user_conf=self.user_path, backup_conf=created
                )
            )
        else:
            self.logger.debug(self.texts["backup_unchanged"])

    def _upgrade_version(self) -> None:
        new_version = self.get_latest_version()
        old_version = self.get_old_version()
        if old_version == new_version:
            self.logger.info(
                self.texts["version_upgrade_none"].format(version=old_version)
            )
            return
        manager = VersionUpgradeManager(self.lang, self.logger)
        final_version = manager.upgrade(old_version)
        if final_version != old_version:
            self.logger.info(
                self.texts["version_upgrade_success"].format(
                    old=old_version, new=final_version
                )
            )

    def merge_configs(self) -> list[str]:
        """Add new default keys to the user config and return their paths."""
        user_config, user_text = load_mapping(self.user_path)
        default_config, default_text = load_mapping(self.default_path)

        new_keys = merge_missing(user_config, default_config)
        if not new_keys:
            self.logger.info(self.texts["merged_config_none"])
            return new_keys

        expected = plain_load(user_text)
        merge_missing(expected, plain_load(default_text))
        write_yaml_checked(self.user_path, dump_yaml(user_config), expected)
        self.logger.info(self.texts["merged_config_success"])
        for key in new_keys:
            self.logger.info(f"  - {key}")
        return new_keys

    def get_extra_keys(self, user, default, path: str = "") -> list[str]:
        """Recursively find keys in user that are not present in default."""
        extra = []
        for key, user_value in user.items():
            current_path = f"{path}.{key}" if path else str(key)
            if key not in default:
                extra.append(current_path)
            elif isinstance(user_value, dict) and isinstance(default[key], dict):
                extra.extend(
                    self.get_extra_keys(user_value, default[key], current_path)
                )
        return extra

    def report_extra_keys(self) -> list[str]:
        """Warn about keys the template does not have. They are kept."""
        user_config, _ = load_mapping(self.user_path)
        default_config, _ = load_mapping(self.default_path)
        extra = self.get_extra_keys(user_config, default_config)
        if extra:
            self.logger.warning(
                self.texts_compare["extra_keys"].format(keys=", ".join(extra))
            )
        return extra

    def sync_comments(self) -> int:
        return CommentSynchronizer(
            self.default_path, self.user_path, self.logger, self.texts_compare
        ).sync()

    def get_latest_version(self) -> str:
        default_config, _ = load_mapping(self.default_path)
        system_config = default_config.get("system_config") or {}
        return str(system_config.get("conf_version", ""))

    def get_old_version(self) -> str:
        """
        Read the version of the user config, before anything is changed.
        If missing, invalid or older than v1.1.1, fall back to v1.1.1.
        """
        user_config, _ = load_mapping(self.user_path)
        system_config = user_config.get("system_config")
        raw_version = None
        if isinstance(system_config, dict):
            raw_version = system_config.get("conf_version")

        try:
            parsed = version.parse(str(raw_version))
        except version.InvalidVersion:
            self.logger.warning(
                self.texts["version_unreadable"].format(version=FALLBACK_VERSION)
            )
            return FALLBACK_VERSION

        if parsed < version.parse(FALLBACK_VERSION):
            self.logger.warning(
                self.texts["version_too_old"].format(
                    found=raw_version, adjusted=FALLBACK_VERSION
                )
            )
            return FALLBACK_VERSION

        self.logger.info(self.texts["current_version"].format(version=raw_version))
        return str(raw_version)
