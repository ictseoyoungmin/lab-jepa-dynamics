from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jd.utils.io import ensure_dir


@dataclass(slots=True)
class EventLogger:
    path: Path

    def log(self, event_type: str, payload: dict[str, Any]) -> None:
        ensure_dir(self.path.parent)
        event = {"type": event_type, "payload": payload}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

