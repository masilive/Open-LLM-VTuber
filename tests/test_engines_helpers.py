"""Helpers for testing engines without their vendor SDKs, models or network."""

import importlib
import sys
from types import ModuleType
from typing import Any

PACKAGE = "src.open_llm_vtuber"


def fake_module(name: str, **attributes: Any) -> ModuleType:
    """Build a stand-in module carrying the given attributes."""
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


def install_modules(monkeypatch, modules: dict[str, Any]) -> None:
    """Make ``import`` find the given stand-ins until the test ends.

    A value of ``None`` makes importing that name raise ImportError, which is
    how a missing optional dependency looks.
    """
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if module is not None and parent is not None:
            monkeypatch.setattr(parent, child, module, raising=False)


def load(monkeypatch, relative_name: str, modules: dict[str, Any] | None = None):
    """Import a package module afresh against the stand-ins.

    Args:
        monkeypatch: The pytest monkeypatch fixture, which undoes everything.
        relative_name: Module name below the package, such as ``tts.edge_tts``.
        modules: Stand-ins for the third-party modules it imports.

    Returns:
        The newly imported module.
    """
    install_modules(monkeypatch, modules or {})
    name = f"{PACKAGE}.{relative_name}"
    parent_name, _, child = name.rpartition(".")
    parent = importlib.import_module(parent_name)
    # Registering both first lets monkeypatch restore the previous state.
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    del sys.modules[name]
    monkeypatch.setattr(parent, child, None, raising=False)
    return importlib.import_module(name)


class Recorder:
    """Callable that remembers its calls and returns or raises a set result."""

    def __init__(self, result: Any = None, error: BaseException | None = None):
        self.calls: list[tuple[tuple, dict]] = []
        self.result = result
        self.error = error

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result

    @property
    def kwargs(self) -> dict:
        """Keyword arguments of the latest call."""
        return self.calls[-1][1]

    @property
    def args(self) -> tuple:
        """Positional arguments of the latest call."""
        return self.calls[-1][0]
