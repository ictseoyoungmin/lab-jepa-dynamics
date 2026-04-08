from __future__ import annotations

from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from jd.types import TensorLike


@dataclass(frozen=True, slots=True)
class AdapterCapabilities:
    supports_attention: bool = False
    supports_teacher_outputs: bool = False
    supports_temporal_tokens: bool = False
    supports_masking: bool = False


@dataclass(frozen=True, slots=True)
class AnalysisSupport:
    supported: bool
    reason: str | None = None


@dataclass(slots=True)
class ObservationUnit:
    name: str
    tensor: TensorLike
    axes: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PredictionOutput:
    prediction: TensorLike | None = None
    target: TensorLike | None = None
    residual: TensorLike | None = None
    uncertainty: TensorLike | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AdapterBatch:
    inputs: TensorLike
    metadata: dict[str, Any] = field(default_factory=dict)
    masks: TensorLike | None = None
    targets: TensorLike | None = None
    frame_indices: Sequence[int] | None = None


class ModelAdapter(ABC):
    """Observation-centric adapter interface for official model implementations."""

    registry_key = "base"
    display_name = "Base Adapter"
    modality = "generic"
    capabilities = AdapterCapabilities()

    def __init__(self, model: Any, config: Mapping[str, Any] | None = None) -> None:
        self.model = model
        self.config = dict(config or {})

    def with_config(self, overrides: Mapping[str, Any] | None = None) -> "ModelAdapter":
        cloned = copy(self)
        cloned.config = dict(self.config)
        cloned.config.update(dict(overrides or {}))
        if hasattr(self, "checkpoint_info"):
            cloned.checkpoint_info = dict(getattr(self, "checkpoint_info"))
        return cloned

    @classmethod
    def default_analysis_support(cls) -> dict[str, AnalysisSupport]:
        predictor_supported = cls.capabilities.supports_masking
        predictor_reason = None
        if not predictor_supported:
            predictor_reason = f"{cls.display_name} does not expose predictor analysis in the current adapter"
        return {
            "repr": AnalysisSupport(supported=True),
            "predictor": AnalysisSupport(
                supported=predictor_supported,
                reason=predictor_reason,
            ),
            "training": AnalysisSupport(
                supported=False,
                reason="training dynamics extraction is not implemented in the current runner yet",
            ),
        }

    def analysis_support(self) -> dict[str, AnalysisSupport]:
        return self.__class__.default_analysis_support()

    @classmethod
    @abstractmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config: Mapping[str, Any] | None = None,
    ) -> "ModelAdapter":
        """Construct an adapter from an official checkpoint."""

    @abstractmethod
    def encode_context(self, batch: AdapterBatch) -> ObservationUnit:
        """Encode the visible context tokens or frames."""

    def encode_target(self, batch: AdapterBatch) -> ObservationUnit:
        raise NotImplementedError(f"{self.display_name} does not expose target encoding yet")

    def predict_target(self, batch: AdapterBatch) -> PredictionOutput:
        raise NotImplementedError(f"{self.display_name} does not expose target prediction yet")

    def get_layer_tokens(self, batch: AdapterBatch) -> list[ObservationUnit]:
        raise NotImplementedError(f"{self.display_name} does not expose layer tokens yet")

    def get_attention(self, batch: AdapterBatch) -> ObservationUnit:
        raise NotImplementedError(f"{self.display_name} does not expose attention maps")

    def get_teacher_outputs(self, batch: AdapterBatch) -> ObservationUnit:
        raise NotImplementedError(f"{self.display_name} does not expose teacher outputs")

    def get_temporal_tokens(self, batch: AdapterBatch) -> ObservationUnit:
        raise NotImplementedError(f"{self.display_name} is not a temporal adapter")

    def observe(self, batch: AdapterBatch) -> dict[str, Any]:
        observations: dict[str, Any] = {"context": self.encode_context(batch)}
        try:
            observations["layer_tokens"] = self.get_layer_tokens(batch)
        except NotImplementedError:
            pass
        try:
            observations["attention"] = self.get_attention(batch)
        except NotImplementedError:
            pass
        try:
            observations["teacher_outputs"] = self.get_teacher_outputs(batch)
        except NotImplementedError:
            pass
        try:
            observations["target"] = self.encode_target(batch)
        except NotImplementedError:
            pass
        try:
            observations["prediction"] = self.predict_target(batch)
        except NotImplementedError:
            pass
        try:
            observations["temporal_tokens"] = self.get_temporal_tokens(batch)
        except NotImplementedError:
            pass
        return observations

    @classmethod
    def list_observation_units(cls) -> list[str]:
        units = ["context", "layer_tokens"]
        if cls.capabilities.supports_masking:
            units.extend(["target", "prediction", "residual"])
        if cls.capabilities.supports_attention:
            units.append("attention")
        if cls.capabilities.supports_teacher_outputs:
            units.append("teacher_outputs")
        if cls.capabilities.supports_temporal_tokens:
            units.append("temporal_tokens")
        return units
