from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from jd.adapters.base import AdapterBatch, AdapterCapabilities, ModelAdapter, ObservationUnit
from jd.backbones import DinoVisionTransformer, build_dino_vit_config
from jd.utils.deps import require_torch


IGNORED_PREFIXES = ("head.", "last_layer.", "projection_head.")
STRIPPED_PREFIXES = ("module.", "backbone.", "student.", "teacher.")


@dataclass(slots=True)
class DINOForwardCache:
    tokens: Any
    cls_tokens: Any
    layer_tokens: list[Any] = field(default_factory=list)
    attentions: list[Any] = field(default_factory=list)


def _select_checkpoint_state(checkpoint: Any, preferred_source: str = "teacher") -> tuple[str, dict]:
    if isinstance(checkpoint, dict):
        for candidate in (preferred_source, "teacher", "student", "state_dict", "model"):
            state = checkpoint.get(candidate)
            if isinstance(state, dict):
                return candidate, state
        if checkpoint and all(isinstance(key, str) for key in checkpoint):
            return "root", checkpoint
    raise ValueError("checkpoint did not contain a supported model state dict")


def _normalize_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in state_dict.items():
        if any(key.startswith(prefix) for prefix in IGNORED_PREFIXES):
            continue
        candidate = key
        changed = True
        while changed:
            changed = False
            for prefix in STRIPPED_PREFIXES:
                if candidate.startswith(prefix):
                    candidate = candidate[len(prefix) :]
                    changed = True
        if any(candidate.startswith(prefix) for prefix in IGNORED_PREFIXES):
            continue
        normalized[candidate] = value
    return normalized


class DINOAdapter(ModelAdapter):
    registry_key = "dino"
    display_name = "DINO (legacy)"
    modality = "image"
    capabilities = AdapterCapabilities(
        supports_attention=True,
        supports_teacher_outputs=True,
        supports_masking=False,
        supports_temporal_tokens=False,
    )

    def __init__(
        self,
        model: Any,
        config: Mapping[str, Any] | None = None,
        checkpoint_info: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(model=model, config=config)
        self.checkpoint_info = dict(checkpoint_info or {})

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config: Mapping[str, Any] | None = None,
    ) -> "DINOAdapter":
        torch = require_torch()
        config = dict(config or {})
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        source, state_dict = _select_checkpoint_state(
            checkpoint,
            preferred_source=str(config.get("weight_source", "teacher")),
        )
        normalized_state = _normalize_state_dict(state_dict)
        backbone_config = build_dino_vit_config(normalized_state, overrides=config)
        model = DinoVisionTransformer(backbone_config).eval()
        missing_keys, unexpected_keys = model.load_pretrained(normalized_state)
        checkpoint_info = {
            "checkpoint_path": str(checkpoint_path),
            "weight_source": source,
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
            "backbone_config": asdict(backbone_config),
        }
        merged_config = dict(asdict(backbone_config))
        merged_config.update(config)
        merged_config["weight_source"] = source
        return cls(model=model, config=merged_config, checkpoint_info=checkpoint_info)

    def encode_context(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="context",
            tensor=cache.tokens,
            axes=("batch", "token", "channel"),
            metadata={"source": "encoder_norm"},
        )

    def get_layer_tokens(self, batch: AdapterBatch) -> list[ObservationUnit]:
        cache = self._forward(batch)
        return [
            ObservationUnit(
                name=f"layer_{index:02d}",
                tensor=tensor,
                axes=("batch", "token", "channel"),
                metadata={"layer_index": index},
            )
            for index, tensor in enumerate(cache.layer_tokens)
        ]

    def get_attention(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        torch = require_torch()
        stacked = torch.stack(cache.attentions, dim=0) if cache.attentions else torch.empty(0)
        return ObservationUnit(
            name="attention",
            tensor=stacked,
            axes=("layer", "batch", "head", "token", "token"),
            metadata={"kind": "self_attention"},
        )

    def get_teacher_outputs(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="teacher_outputs",
            tensor=cache.cls_tokens,
            axes=("batch", "channel"),
            metadata={"weight_source": self.config.get("weight_source", "teacher")},
        )

    def observe(self, batch: AdapterBatch) -> dict[str, Any]:
        cache = self._forward(batch)
        torch = require_torch()
        layer_stack = torch.stack(cache.layer_tokens, dim=0) if cache.layer_tokens else torch.empty(0)
        attention_stack = torch.stack(cache.attentions, dim=0) if cache.attentions else torch.empty(0)
        return {
            "context": ObservationUnit(
                name="context",
                tensor=cache.tokens,
                axes=("batch", "token", "channel"),
                metadata={"source": "encoder_norm"},
            ),
            "layer_tokens": ObservationUnit(
                name="layer_tokens",
                tensor=layer_stack,
                axes=("layer", "batch", "token", "channel"),
                metadata={"depth": len(cache.layer_tokens)},
            ),
            "attention": ObservationUnit(
                name="attention",
                tensor=attention_stack,
                axes=("layer", "batch", "head", "token", "token"),
                metadata={"kind": "self_attention"},
            ),
            "teacher_outputs": ObservationUnit(
                name="teacher_outputs",
                tensor=cache.cls_tokens,
                axes=("batch", "channel"),
                metadata={"weight_source": self.config.get("weight_source", "teacher")},
            ),
        }

    def _forward(self, batch: AdapterBatch) -> DINOForwardCache:
        torch = require_torch()
        with torch.no_grad():
            outputs = self.model.forward_features(
                batch.inputs,
                return_all_tokens=True,
                return_attention=True,
            )
        return DINOForwardCache(
            tokens=outputs["tokens"].detach().cpu(),
            cls_tokens=outputs["cls"].detach().cpu(),
            layer_tokens=[tensor.detach().cpu() for tensor in outputs["layer_tokens"]],
            attentions=[tensor.detach().cpu() for tensor in outputs["attentions"]],
        )
