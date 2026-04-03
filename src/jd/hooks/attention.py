from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class AttentionRecorder:
    records: dict[str, Any] = field(default_factory=dict)

    def record(self, name: str, tensor: Any) -> None:
        self.records[name] = tensor

