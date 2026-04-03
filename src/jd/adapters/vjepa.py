from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from jd.adapters.base import (
    AdapterBatch,
    AdapterCapabilities,
    ModelAdapter,
    ObservationUnit,
    PredictionOutput,
)
from jd.backbones import VJEPAImageModel, build_vjepa_config, vjepa_config_asdict
from jd.data.masking import scatter_patch_scores
from jd.utils.deps import require_torch


STRIPPED_PREFIXES = ("module.",)


@dataclass(slots=True)
class VJEPAForwardCache:
    context_tokens: Any
    layer_tokens: list[Any] = field(default_factory=list)
    target_tokens: Any = None
    prediction_tokens: Any = None
    residual_tokens: Any = None
    uncertainty_map: Any = None
    mask_map: Any = None
    target_positions: Any = None


def _strip_prefixes(key: str) -> str:
    candidate = key
    changed = True
    while changed:
        changed = False
        for prefix in STRIPPED_PREFIXES:
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix) :]
                changed = True
    return candidate


def _extract_named_state(checkpoint: Any, names: tuple[str, ...]) -> dict[str, Any] | None:
    if not isinstance(checkpoint, dict):
        return None
    for name in names:
        state = checkpoint.get(name)
        if isinstance(state, dict):
            return {_strip_prefixes(key): value for key, value in state.items()}
    return None


def _split_prefixed_state(root_state: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for key, value in root_state.items():
        candidate = _strip_prefixes(key)
        if candidate.startswith(prefix):
            state[candidate[len(prefix) :]] = value
    return state


def _load_vjepa_state(checkpoint: Any) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    root_state = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(root_state, dict):
        root_state = checkpoint if isinstance(checkpoint, dict) else None
    if root_state is None:
        raise ValueError("checkpoint did not contain a supported state dict")

    encoder_state = _extract_named_state(checkpoint, ("encoder", "context_encoder"))
    target_state = _extract_named_state(checkpoint, ("target_encoder", "target"))
    predictor_state = _extract_named_state(checkpoint, ("predictor",))

    if encoder_state is None:
        encoder_state = _split_prefixed_state(root_state, "encoder.")
    if target_state is None:
        target_state = _split_prefixed_state(root_state, "target_encoder.")
    if predictor_state is None:
        predictor_state = _split_prefixed_state(root_state, "predictor.")

    if not encoder_state:
        raise ValueError("could not resolve a V-JEPA encoder state dict from the checkpoint")
    if not predictor_state:
        raise ValueError("could not resolve a V-JEPA predictor state dict from the checkpoint")
    return encoder_state, target_state or None, predictor_state


class VJEPAAdapter(ModelAdapter):
    registry_key = "vjepa"
    display_name = "V-JEPA"
    modality = "video"
    capabilities = AdapterCapabilities(
        supports_attention=False,
        supports_teacher_outputs=False,
        supports_masking=True,
        supports_temporal_tokens=True,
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
    ) -> "VJEPAAdapter":
        torch = require_torch()
        config = dict(config or {})
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        encoder_state, target_state, predictor_state = _load_vjepa_state(checkpoint)
        model_config = build_vjepa_config(encoder_state, predictor_state=predictor_state, overrides=config)
        model = VJEPAImageModel(model_config).eval()
        load_info = model.load_pretrained(encoder_state, target_state, predictor_state)
        checkpoint_info = {
            "checkpoint_path": str(checkpoint_path),
            "backbone_config": vjepa_config_asdict(model_config),
            "load_info": load_info,
            "has_target_encoder": target_state is not None,
        }
        merged_config = vjepa_config_asdict(model_config)
        merged_config.update(config)
        return cls(model=model, config=merged_config, checkpoint_info=checkpoint_info)

    def encode_context(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="context",
            tensor=cache.context_tokens,
            axes=("batch", "time_patch", "channel"),
            metadata={"masked_future_frames": True},
        )

    def encode_target(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="target",
            tensor=cache.target_tokens,
            axes=("batch", "target_token", "channel"),
            metadata={},
        )

    def predict_target(self, batch: AdapterBatch) -> PredictionOutput:
        cache = self._forward(batch)
        return PredictionOutput(
            prediction=cache.prediction_tokens,
            target=cache.target_tokens,
            residual=cache.residual_tokens,
            uncertainty=cache.uncertainty_map,
            metadata={"target_positions": cache.target_positions.tolist()},
        )

    def get_temporal_tokens(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="temporal_tokens",
            tensor=cache.context_tokens,
            axes=("batch", "time_patch", "channel"),
            metadata={"num_frames": int(self.config.get("num_frames", 0))},
        )

    def observe(self, batch: AdapterBatch) -> dict[str, ObservationUnit]:
        cache = self._forward(batch)
        torch = require_torch()
        layer_stack = torch.stack(cache.layer_tokens, dim=0) if cache.layer_tokens else torch.empty(0)
        return {
            "context": ObservationUnit(
                name="context",
                tensor=cache.context_tokens,
                axes=("batch", "time_patch", "channel"),
                metadata={"masked_future_frames": True},
            ),
            "layer_tokens": ObservationUnit(
                name="layer_tokens",
                tensor=layer_stack,
                axes=("layer", "batch", "time_patch", "channel"),
                metadata={"depth": len(cache.layer_tokens)},
            ),
            "target": ObservationUnit(
                name="target",
                tensor=cache.target_tokens,
                axes=("batch", "target_token", "channel"),
                metadata={},
            ),
            "prediction": ObservationUnit(
                name="prediction",
                tensor=cache.prediction_tokens,
                axes=("batch", "target_token", "channel"),
                metadata={},
            ),
            "residual": ObservationUnit(
                name="residual",
                tensor=cache.residual_tokens,
                axes=("batch", "target_token", "channel"),
                metadata={},
            ),
            "uncertainty_map": ObservationUnit(
                name="uncertainty_map",
                tensor=cache.uncertainty_map,
                axes=("batch", "frame", "patch_row", "patch_col"),
                metadata={},
            ),
            "mask_map": ObservationUnit(
                name="mask_map",
                tensor=cache.mask_map,
                axes=("batch", "frame", "patch_row", "patch_col"),
                metadata={"mask_ratio": float(cache.mask_map.float().mean())},
            ),
            "temporal_tokens": ObservationUnit(
                name="temporal_tokens",
                tensor=cache.context_tokens,
                axes=("batch", "time_patch", "channel"),
                metadata={"num_frames": int(self.config.get("num_frames", 0))},
            ),
        }

    def _forward(self, batch: AdapterBatch) -> VJEPAForwardCache:
        torch = require_torch()
        video = batch.inputs
        if video.ndim != 5:
            raise ValueError(f"V-JEPA expects 5D video input, got shape {tuple(video.shape)}")

        batch_size, frames, channels, height, width = video.shape
        patch_size = int(self.config.get("patch_size", 16))
        grid_height = height // patch_size
        grid_width = width // patch_size
        patch_count = grid_height * grid_width
        masked_frames = int(self.config.get("temporal_mask_frames", 1))
        masked_frames = max(1, min(frames, masked_frames))

        mask_map = torch.zeros((batch_size, frames, grid_height, grid_width), dtype=torch.bool)
        mask_map[:, frames - masked_frames :, :, :] = True
        masked_video = video.clone()
        masked_video[:, frames - masked_frames :, :, :, :] = 0.0

        target_positions = torch.nonzero(mask_map[0].reshape(-1), as_tuple=False).squeeze(-1)
        expanded_positions = target_positions.unsqueeze(0).expand(batch_size, -1)

        with torch.no_grad():
            context_outputs = self.model.encode_frames(masked_video)
            target_outputs = self.model.encode_target_frames(video)
            context_flat = context_outputs["patch_tokens"].reshape(batch_size, frames * patch_count, -1)
            prediction_tokens = self.model.predict(context_flat, expanded_positions)

        target_flat = target_outputs["patch_tokens"].reshape(batch_size, frames * patch_count, -1)
        target_tokens = target_flat[:, target_positions]
        residual_tokens = prediction_tokens - target_tokens
        residual_norm = torch.linalg.vector_norm(residual_tokens, dim=-1)
        uncertainty_map = torch.stack(
            [
                scatter_patch_scores(
                    mask_map[batch_index].reshape(frames, -1),
                    target_positions,
                    residual_norm[batch_index],
                ).reshape(frames, grid_height, grid_width)
                for batch_index in range(batch_size)
            ],
            dim=0,
        )

        layer_tokens = [
            layer[:, :, 1:, :].reshape(batch_size, frames * patch_count, -1).detach().cpu()
            for layer in context_outputs["layer_tokens"]
        ]
        context_tokens = context_outputs["patch_tokens"].reshape(batch_size, frames * patch_count, -1)

        return VJEPAForwardCache(
            context_tokens=context_tokens.detach().cpu(),
            layer_tokens=layer_tokens,
            target_tokens=target_tokens.detach().cpu(),
            prediction_tokens=prediction_tokens.detach().cpu(),
            residual_tokens=residual_tokens.detach().cpu(),
            uncertainty_map=uncertainty_map.detach().cpu(),
            mask_map=mask_map.detach().cpu(),
            target_positions=target_positions.detach().cpu(),
        )
