# upgrade/comment_sync.py
import copy
from typing import Dict
from logging import Logger

from ruamel.yaml.comments import CommentedMap

from upgrade_codes.upgrade_core.file_utils import (
    dump_yaml,
    load_mapping,
    plain_load,
    write_yaml_checked,
)


def _kind(value) -> str:
    if isinstance(value, dict):
        return "mapping"
    if isinstance(value, list):
        return "sequence"
    return "scalar"


class CommentSynchronizer:
    """Add template comments to user config keys that have none."""

    def __init__(
        self,
        default_path: str,
        user_path: str,
        logger: Logger,
        texts_compare: Dict[str, str],
    ):
        self.default_path = default_path
        self.user_path = user_path
        self.logger = logger
        self.texts_compare = texts_compare

    def sync(self) -> int:
        """Fill in missing comments without touching the user's own.

        Returns:
            Number of keys that received a comment. A failure is logged and
            leaves the file unchanged.
        """
        try:
            default_tree, _ = load_mapping(self.default_path)
            user_tree, user_text = load_mapping(self.user_path)
            added = self._fill(default_tree, user_tree)
            if added:
                write_yaml_checked(
                    self.user_path, dump_yaml(user_tree), plain_load(user_text)
                )
                self.logger.info(
                    self.texts_compare["comment_sync_success"].format(count=added)
                )
            else:
                self.logger.info(self.texts_compare["comments_up_to_date"])
            return added
        except Exception as e:
            self.logger.error(self.texts_compare["comment_sync_error"].format(error=e))
            return 0

    def _fill(self, default_node: CommentedMap, user_node: CommentedMap) -> int:
        added = 0
        for key, default_value in default_node.items():
            if key not in user_node:
                continue
            user_value = user_node[key]
            if (
                key in default_node.ca.items
                and key not in user_node.ca.items
                and _kind(default_value) == _kind(user_value)
            ):
                user_node.ca.items[key] = copy.deepcopy(default_node.ca.items[key])
                added += 1
            if isinstance(default_value, CommentedMap) and isinstance(
                user_value, CommentedMap
            ):
                added += self._fill(default_value, user_value)
        return added
