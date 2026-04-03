from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class DashboardSpec:
    title: str
    sections: list[str] = field(default_factory=list)

