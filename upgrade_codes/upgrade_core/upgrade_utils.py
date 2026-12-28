import os
import platform
import shutil
import subprocess
import time
from typing import Callable, Any

from upgrade_codes.upgrade_core.constants import TEXTS


class UpgradeUtility:
    def __init__(self, logger, lang):
        self.logger = logger
        self.lang = lang
        self.texts = TEXTS[lang]

    def run_command(self, command: list[str]):
        """Run a command without a shell and return (success, output)."""
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            return True, result.stdout
        except subprocess.CalledProcessError as e:
            return (
                False,
                f"Command failed with error code {e.returncode}\n"
                f"Error: {e.stdout}{e.stderr}",
            )
        except Exception as e:
            return False, f"Unexpected error: {str(e)}"

    def check_git_installed(self):
        """Check if Git is installed"""
        return shutil.which("git") is not None

    def log_system_info(self):
        """Log detailed system information"""
        texts = self.texts

        # Log OS info
        os_name = platform.system()
        os_version = platform.version()
        python_version = platform.python_version()
        self.logger.info(
            texts["env_info"].format(
                os_name=os_name, os_version=os_version, python_version=python_version
            )
        )

        # Log Git version
        success, git_version = self.run_command(["git", "--version"])
        if success:
            self.logger.info(
                texts["git_version"].format(git_version=git_version.strip())
            )

        # Log current branch
        success, branch = self.run_command(["git", "branch", "--show-current"])
        if success:
            self.logger.info(texts["current_branch"].format(branch=branch.strip()))

    def time_operation(self, func: Callable[..., Any], *args, **kwargs):
        """Time an operation and return result with timing information"""
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed = end_time - start_time
        return result, elapsed

    def get_submodule_list(self):
        """Get a list of submodules"""
        if not os.path.exists(".gitmodules"):
            return []

        # -z keeps names and paths that contain spaces intact.
        success, output = self.run_command(
            ["git", "config", "-z", "--file", ".gitmodules", "--get-regexp", "path$"]
        )
        if not success:
            return []

        submodules = []
        for entry in output.split("\0"):
            key, _, path = entry.partition("\n")
            if key.endswith(".path") and path:
                submodules.append(path)

        return submodules
