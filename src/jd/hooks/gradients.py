from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class GradientNormTracker:
    values: list[float] = field(default_factory=list)

    def update(self, grad_norm: float) -> None:
        self.values.append(float(grad_norm))

