from __future__ import annotations

import importlib


def require_module(name: str, install_hint: str | None = None):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        hint = f" Install with `{install_hint}`." if install_hint else ""
        raise RuntimeError(f"Required dependency '{name}' is not installed.{hint}") from exc


def require_torch():
    return require_module("torch", "pip install torch")

