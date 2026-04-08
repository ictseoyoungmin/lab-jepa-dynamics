from __future__ import annotations

from pathlib import Path
from typing import Any

from jd.utils.deps import require_module


def load_yaml_config(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    yaml = require_module("yaml", "pip install pyyaml")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"expected mapping config in {path}")
    return payload


def default_model_config_path(model_name: str) -> Path:
    return Path("configs") / "model" / f"{model_name}.yaml"


def resolve_checkpoint_source(
    model_name: str,
    explicit_source: str | Path | None,
    model_config: dict[str, Any] | None = None,
) -> str:
    if explicit_source is not None:
        return str(explicit_source)

    config = dict(model_config or {})
    for key in ("checkpoint", "hf_repo_id"):
        value = config.get(key)
        if value not in {None, "", "null"}:
            return str(value)

    raise ValueError(
        f"no checkpoint source provided for model '{model_name}'. "
        "Pass --ckpt or set checkpoint/hf_repo_id in the model config."
    )


def _assign_nested_value(payload: dict[str, Any], key: str, value: Any) -> None:
    parts = [part for part in key.split(".") if part]
    if not parts:
        raise ValueError("override key cannot be empty")
    cursor = payload
    for part in parts[:-1]:
        child = cursor.get(part)
        if child is None:
            child = {}
            cursor[part] = child
        if not isinstance(child, dict):
            raise ValueError(f"override path '{key}' collides with an existing non-mapping value")
        cursor = child
    cursor[parts[-1]] = value


def parse_override_items(items: list[str] | None) -> dict[str, Any]:
    if not items:
        return {}
    yaml = require_module("yaml", "pip install pyyaml")
    overrides: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override '{item}' must use KEY=VALUE format")
        key, raw_value = item.split("=", 1)
        parsed_value = yaml.safe_load(raw_value)
        _assign_nested_value(overrides, key.strip(), parsed_value)
    return overrides
