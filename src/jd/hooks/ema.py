from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class EMADriftTracker:
    values: list[float] = field(default_factory=list)

    def update(self, drift: float) -> None:
        self.values.append(float(drift))

