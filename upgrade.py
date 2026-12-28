import sys
import time

from upgrade_codes.upgrade_manager import UpgradeManager
from upgrade_codes.upgrade_core.constants import TEXTS, get_current_script_version

AHEAD_BEHIND = ["git", "rev-list", "--left-right", "--count", "HEAD...@{upstream}"]


def run_upgrade(upgrade_manager: UpgradeManager) -> int:
    """Pull the latest code and update the user config.

    Returns:
        Process exit code: 0 on success or when the user declines.
    """
    logger = upgrade_manager.logger
    start_time = time.time()
    texts = TEXTS[upgrade_manager.lang]

    logger.info(texts["welcome_message"].format(version=get_current_script_version()))
    logger.info(texts["start_upgrade"])
    upgrade_manager.log_system_info()

    if not upgrade_manager.check_git_installed():
        logger.error(texts["git_not_found"])
        return 1

    try:
        response = input("\033[93m" + texts["operation_preview"] + "\033[0m")
    except EOFError:
        return 1
    if response.strip().lower() != "y":
        return 0

    success, error_msg = upgrade_manager.run_command(
        ["git", "rev-parse", "--is-inside-work-tree"]
    )
    if not success:
        logger.error(texts["not_git_repo"])
        logger.error(f"Error details: {error_msg}")
        return 1

    if _has_unpushed_commits(upgrade_manager, texts):
        return 1

    # Untracked files are left alone: git stash does not save them.
    logger.info(texts["checking_stash"])
    success, changes = upgrade_manager.run_command(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    )
    if not success:
        logger.error(f"Failed to check git status: {changes}")
        return 1

    stash = None
    if changes.strip():
        change_count = len(changes.strip().splitlines())
        logger.debug(texts["detected_changes"].format(count=change_count))
        logger.warning(texts["uncommitted"])
        previous = _stash_head(upgrade_manager)
        success, output = _timed(
            upgrade_manager, texts, ["git", "stash", "push"], "git stash"
        )
        if not success:
            logger.error(texts["stash_error"])
            logger.error(f"Error details: {output}")
            return 1
        # git exits 0 without creating anything if there is nothing to save.
        current = _stash_head(upgrade_manager)
        if current != previous:
            stash = current
            logger.info(texts["changes_stashed"])

    pulled = submodules_updated = False
    try:
        pulled = _pull(upgrade_manager, texts)
        if pulled:
            submodules_updated = _update_submodules(upgrade_manager, texts)
    finally:
        # Restore before touching the config, so local edits to files the
        # config upgrade rewrites are not in the way.
        restored = stash is None or _restore_stash(upgrade_manager, texts, stash)
    if not pulled or not restored:
        return 1

    try:
        upgrade_manager.sync_user_config()
        config_updated = upgrade_manager.update_user_config()
    except Exception as e:
        logger.error(texts["config_update_failed"].format(error=e))
        return 1

    if not (config_updated and submodules_updated):
        logger.warning(texts["upgrade_incomplete"])
        return 1

    logger.info(texts["finish_upgrade"].format(time=time.time() - start_time))
    logger.info(texts["upgrade_complete"])
    logger.info(texts["check_config"])
    logger.info(texts["resolve_conflicts"])
    logger.info(texts["check_backup"])
    return 0


def _timed(upgrade_manager, texts, command, name):
    result, elapsed = upgrade_manager.time_operation(
        upgrade_manager.run_command, command
    )
    upgrade_manager.logger.debug(
        texts["operation_time"].format(operation=name, time=elapsed)
    )
    return result


def _has_unpushed_commits(upgrade_manager, texts) -> bool:
    logger = upgrade_manager.logger
    logger.info(texts["checking_ahead_status"])
    success, counts = upgrade_manager.run_command(AHEAD_BEHIND)
    if not success:
        # No upstream; the pull reports that.
        return False
    ahead = int(counts.split()[0])
    if ahead == 0:
        return False
    _, branch = upgrade_manager.run_command(["git", "branch", "--show-current"])
    logger.error(texts["local_ahead"].format(count=ahead, branch=branch.strip()))
    logger.error(texts["push_blocked"])
    logger.info(texts["backup_suggestion"])
    logger.warning(texts["abort_upgrade"])
    return True


def _stash_head(upgrade_manager) -> str | None:
    success, output = upgrade_manager.run_command(
        ["git", "rev-parse", "-q", "--verify", "refs/stash"]
    )
    return output.strip() if success else None


def _restore_stash(upgrade_manager, texts, stash: str) -> bool:
    """Pop the stash made by this run, and only that one."""
    logger = upgrade_manager.logger
    logger.warning(texts["restoring"])
    success, output = upgrade_manager.run_command(
        ["git", "stash", "list", "--format=%H"]
    )
    entries = output.split() if success else []
    if stash not in entries:
        logger.error(texts["stash_missing"])
        return False
    success, output = _timed(
        upgrade_manager,
        texts,
        ["git", "stash", "pop", f"stash@{{{entries.index(stash)}}}"],
        "git stash pop",
    )
    if not success:
        logger.error(texts["conflict_warning"])
        logger.error(f"Error details: {output}")
        logger.warning(texts["manual_resolve"])
        logger.info(texts["stash_list"])
        logger.info(texts["stash_pop"])
    return success


def _pull(upgrade_manager, texts) -> bool:
    logger = upgrade_manager.logger
    logger.info(texts["checking_remote"])
    success, _ = _timed(upgrade_manager, texts, ["git", "fetch"], "git fetch")
    if success:
        success, counts = upgrade_manager.run_command(AHEAD_BEHIND)
        if success:
            behind = int(counts.split()[1])
            if behind > 0:
                logger.info(texts["remote_behind"].format(count=behind))
            else:
                logger.info(texts["remote_ahead"])

    logger.info(texts["pulling"])
    success, output = _timed(
        upgrade_manager, texts, ["git", "pull", "--ff-only"], "git pull"
    )
    if not success:
        logger.error(texts["pull_error"])
        logger.error(f"Error details: {output}")
    return success


def _update_submodules(upgrade_manager, texts) -> bool:
    logger = upgrade_manager.logger
    submodules = upgrade_manager.get_submodule_list()
    if not submodules:
        logger.info(texts["no_submodules"])
        return True

    logger.info(texts["updating_submodules"])
    update = ["git", "submodule", "update", "--init", "--recursive"]
    success, output = _timed(upgrade_manager, texts, update, "git submodule update")
    if not success:
        # The submodule may have moved to another URL since it was cloned.
        upgrade_manager.run_command(["git", "submodule", "sync", "--recursive"])
        success, output = _timed(upgrade_manager, texts, update, "git submodule update")
    if not success:
        logger.error(texts["submodule_update_error"])
        logger.error(f"Error details: {output}")
        return False
    for submodule in submodules:
        logger.debug(texts["submodule_updated"].format(submodule=submodule))
    return True


def main() -> int:
    # A redirected Windows console may not be able to encode every symbol.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    upgrade_manager = UpgradeManager()
    upgrade_manager.check_user_config_exists()
    return run_upgrade(upgrade_manager)


if __name__ == "__main__":
    sys.exit(main())
