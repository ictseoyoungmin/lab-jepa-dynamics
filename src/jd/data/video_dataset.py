from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class VideoSample:
    path: Path
    index: int
    num_frames: int | None = None

