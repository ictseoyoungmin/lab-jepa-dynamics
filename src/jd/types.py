from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


TensorLike = Any


@dataclass(slots=True)
class RunRequest:
    command: str
    model: str | None = None
    checkpoint: Path | None = None
    data: Path | None = None
    output_dir: Path = Path("outputs")
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RunArtifact:
    kind: str
    path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RunnerResult:
    command: str
    summary: str
    artifacts: list[RunArtifact] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

