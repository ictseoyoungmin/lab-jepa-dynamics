from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, contents: str) -> None:
    ensure_dir(path.parent)
    path.write_text(contents, encoding="utf-8")


def make_run_dir(root: Path, stem: str) -> Path:
    ensure_dir(root)
    while True:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        candidate = root / f"{stem}_{timestamp}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
