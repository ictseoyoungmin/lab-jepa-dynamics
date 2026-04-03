from __future__ import annotations

import os
from pathlib import Path

from jd.utils.deps import require_torch


HF_CACHE_DIR = Path(".cache") / "huggingface"


def normalize_pretrained_source(source: str | Path) -> str:
    if isinstance(source, Path):
        text = str(source)
    else:
        text = source
    return text.replace("\\", "/")


def is_hf_repo_id(source: str | Path) -> bool:
    normalized = normalize_pretrained_source(source)
    return "/" in normalized and not Path(source).exists()


def hf_cache_dir() -> str:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return str(HF_CACHE_DIR)


def configure_hf_environment() -> str:
    cache_dir = hf_cache_dir()
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return cache_dir


def resolve_torch_dtype(dtype_name: str | None):
    if dtype_name in {None, "", "null", "auto"}:
        return None
    torch = require_torch()
    if not hasattr(torch, dtype_name):
        raise ValueError(f"unsupported torch dtype '{dtype_name}'")
    return getattr(torch, dtype_name)
