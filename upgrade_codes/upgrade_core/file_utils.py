"""Safe file handling for the upgrade tools: atomic writes and backups."""

import os
import shutil
import tempfile
from datetime import datetime
from io import StringIO
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from src.open_llm_vtuber.config_manager.utils import load_text_file_with_guess_encoding

BACKUP_DIR = "config_backups"


class ConfigError(Exception):
    """A config file cannot be read or safely rewritten."""


def new_yaml() -> YAML:
    """Return a round-trip YAML handler that keeps quotes and long lines."""
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    return yaml


def read_text(path: str | Path) -> str:
    """Read a text file as UTF-8 (with or without BOM) or a guessed encoding."""
    try:
        with open(path, "r", encoding="utf-8-sig") as file:
            return file.read()
    except UnicodeDecodeError:
        text = load_text_file_with_guess_encoding(str(path))
        if text is None:
            raise ConfigError(f"Cannot decode {path}")
        return text


def _yaml_error(source: str, error: YAMLError) -> ConfigError:
    # The parser's own message quotes the file, which may contain API keys.
    mark = getattr(error, "problem_mark", None)
    where = f" near line {mark.line + 1}" if mark else ""
    return ConfigError(f"{source} is not valid YAML{where}")


def plain_load(text: str, source: str = "YAML"):
    """Parse YAML into plain Python objects."""
    try:
        return YAML(typ="safe", pure=True).load(text)
    except YAMLError as error:
        raise _yaml_error(source, error) from None


def load_mapping(path: str | Path):
    """Load a YAML mapping for round-trip editing.

    Args:
        path: File to load.

    Returns:
        The parsed mapping and the text it was parsed from.

    Raises:
        ConfigError: If the file is not valid YAML or not a mapping.
    """
    text = read_text(path)
    try:
        data = new_yaml().load(text)
    except YAMLError as error:
        raise _yaml_error(str(path), error) from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} does not contain a YAML mapping")
    return data, text


def dump_yaml(data) -> str:
    """Serialize round-trip YAML data to text."""
    stream = StringIO()
    new_yaml().dump(data, stream)
    return stream.getvalue()


def write_bytes_atomic(
    path: str | Path, data: bytes, mode_from: str | Path | None = None
) -> None:
    """Replace a file in one step, so a failure never leaves it truncated.

    Symlinks are followed, keeping a linked config (as in Docker) linked.

    Args:
        path: File to write.
        data: New content.
        mode_from: File to copy permissions from; defaults to the old file.
    """
    target = Path(os.path.realpath(path))
    handle, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temp = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        source = Path(mode_from) if mode_from else target
        if source.exists():
            shutil.copymode(source, temp)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def write_text_atomic(path: str | Path, text: str) -> None:
    """Atomically write UTF-8 text, keeping the file's existing line endings."""
    target = Path(path)
    if target.exists() and b"\r\n" in target.read_bytes():
        text = text.replace("\n", "\r\n")
    write_bytes_atomic(target, text.encode("utf-8"))


def write_yaml_checked(path: str | Path, text: str, expected) -> None:
    """Atomically write YAML only if it parses back to the expected data."""
    if plain_load(text, f"The new content of {path}") != expected:
        raise ConfigError(f"Refusing to write {path}: rewriting would change values")
    write_text_atomic(path, text)


def _save_backup(directory: Path, source: Path, data: bytes) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    number = 0
    while True:
        backup = directory / f"{source.name}.{stamp}-{number:03d}.bak"
        if not backup.exists():
            break
        number += 1
    write_bytes_atomic(backup, data, mode_from=source)
    return backup


def backup_file(
    source: str | Path,
    latest: str | Path | None = None,
    backup_dir: str | Path = BACKUP_DIR,
) -> Path | None:
    """Keep a timestamped copy of every distinct version of a file.

    Args:
        source: File to back up.
        latest: Optional fixed-name copy that always mirrors ``source``.
        backup_dir: History directory. It ignores itself in git.

    Returns:
        The new timestamped backup, or None if this content is already the
        newest one in the history.
    """
    source = Path(source)
    directory = Path(backup_dir)
    data = source.read_bytes()
    directory.mkdir(parents=True, exist_ok=True)
    ignore = directory / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")

    history = sorted(directory.glob(f"{source.name}.*.bak"))
    latest_data = None
    if latest and Path(latest).exists():
        latest_data = Path(latest).read_bytes()
    # Keep a fixed-name backup written before there was a history.
    if not history and latest_data not in (None, data):
        history.append(_save_backup(directory, source, latest_data))

    created = None
    if not history or history[-1].read_bytes() != data:
        created = _save_backup(directory, source, data)
    if latest and latest_data != data:
        write_bytes_atomic(latest, data, mode_from=source)
    return created
