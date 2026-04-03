from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar


T = TypeVar("T")


@dataclass(slots=True)
class Registry(Generic[T]):
    name: str
    items: dict[str, T] = field(default_factory=dict)

    def register(self, key: str, value: T) -> None:
        if key in self.items:
            raise KeyError(f"{self.name} registry already contains key '{key}'")
        self.items[key] = value

    def get(self, key: str) -> T:
        try:
            return self.items[key]
        except KeyError as exc:
            available = ", ".join(sorted(self.items))
            raise KeyError(f"unknown {self.name} key '{key}'. available: {available}") from exc

