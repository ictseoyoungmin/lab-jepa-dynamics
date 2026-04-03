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
