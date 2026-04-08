from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from jd.adapters.base import AdapterBatch, AdapterCapabilities, AnalysisSupport, ModelAdapter, ObservationUnit
from jd.adapters.base import PredictionOutput
from jd.data.masking import scatter_patch_scores
from jd.utils.deps import require_torch
from jd.utils.official_vjepa2 import load_official_vjepa2_bundle


def _normalize_video(video, mean_values: list[float], std_values: list[float]):
    torch = require_torch()
    mean = torch.tensor(mean_values, dtype=video.dtype, device=video.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(std_values, dtype=video.dtype, device=video.device).view(1, -1, 1, 1, 1)
    return (video - mean) / std


class _OfficialVJEPA2BaseAdapter(ModelAdapter):
    modality = "video"
    capabilities = AdapterCapabilities(
        supports_attention=False,
        supports_teacher_outputs=False,
        supports_masking=False,
        supports_temporal_tokens=True,
    )
    official_variant = ""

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
    ) -> "_OfficialVJEPA2BaseAdapter":
        payload = dict(config or {})
        payload.setdefault("backend", "official_repo")
        payload.setdefault("official_variant", cls.official_variant)
        model_bundle, merged_config, checkpoint_info = load_official_vjepa2_bundle(
            checkpoint_path,
            variant=cls.official_variant,
            config=payload,
        )
        return cls(model=model_bundle, config=merged_config, checkpoint_info=checkpoint_info)

    def encode_context(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="context",
            tensor=cache["context"],
            axes=("batch", "time_patch", "channel"),
            metadata={"backend": "official_repo", "official_variant": self.official_variant},
        )

    def analysis_support(self) -> dict[str, AnalysisSupport]:
        support = super().analysis_support()
        predictor_dim = int(self.config.get("predictor_output_dim", 0) or 0)
        encoder_dim = int(self.config.get("embed_dim", 0) or 0)
        if self.capabilities.supports_masking and (
            predictor_dim <= 0 or encoder_dim <= 0 or predictor_dim == encoder_dim
        ):
            support["predictor"] = AnalysisSupport(supported=True)
        else:
            support["predictor"] = AnalysisSupport(
                supported=False,
                reason=self._predictor_guard_message(),
            )
        return support

    def get_temporal_tokens(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="temporal_tokens",
            tensor=cache["context"],
            axes=("batch", "time_patch", "channel"),
            metadata={"backend": "official_repo", "official_variant": self.official_variant},
        )

    def observe(self, batch: AdapterBatch) -> dict[str, ObservationUnit]:
        cache = self._forward(batch)
        metadata = {
            "backend": "official_repo",
            "official_variant": self.official_variant,
            "layer_indices": list(cache["layer_indices"]),
            "mask_ratio": float(cache["mask_map"].float().mean()),
        }
        return {
            "context": ObservationUnit(
                name="context",
                tensor=cache["context"],
                axes=("batch", "time_patch", "channel"),
                metadata=metadata,
            ),
            "layer_tokens": ObservationUnit(
                name="layer_tokens",
                tensor=cache["layer_tokens"],
                axes=("layer", "batch", "time_patch", "channel"),
                metadata=metadata | {"depth": int(cache["layer_tokens"].shape[0])},
            ),
            "temporal_tokens": ObservationUnit(
                name="temporal_tokens",
                tensor=cache["context"],
                axes=("batch", "time_patch", "channel"),
                metadata=metadata,
            ),
        }

    def _predictor_guard_message(self) -> str:
        predictor_dim = int(self.config.get("predictor_output_dim", 0) or 0)
        encoder_dim = int(self.config.get("embed_dim", 0) or 0)
        if predictor_dim and encoder_dim and predictor_dim != encoder_dim:
            return (
                f"{self.display_name} predictor outputs are projected into a {predictor_dim}-dim "
                f"distillation space, but the available encoder tokens are {encoder_dim}-dim. "
                "This checkpoint does not include the external teacher targets required to "
                "compute JEPA-style predictor residuals."
            )
        return f"{self.display_name} does not expose predictor outputs through the current adapter"

    def encode_target(self, batch: AdapterBatch) -> ObservationUnit:
        raise NotImplementedError(self._predictor_guard_message())

    def predict_target(self, batch: AdapterBatch) -> PredictionOutput:
        raise NotImplementedError(self._predictor_guard_message())

    def _forward(self, batch: AdapterBatch) -> dict[str, Any]:
        torch = require_torch()
        video = batch.inputs
        if video.ndim != 5:
            raise ValueError(
                f"{self.display_name} expects 5D video input, got shape {tuple(video.shape)}"
            )

        batch_size, frames, channels, height, width = video.shape
        patch_size = int(self.config.get("patch_size", 16))
        tubelet_size = int(self.config.get("tubelet_size", 2))
        if frames % tubelet_size != 0:
            raise ValueError(
                f"{self.display_name} requires frame count divisible by tubelet_size "
                f"({frames} vs {tubelet_size})"
            )
        grid_height = height // patch_size
        grid_width = width // patch_size
        time_tokens = frames // tubelet_size
        patch_count = grid_height * grid_width
        total_tokens = time_tokens * patch_count
        if total_tokens <= 0:
            raise ValueError("computed zero official V-JEPA2 tokens from the given input")

        masked_frames = int(self.config.get("temporal_mask_frames", tubelet_size))
        masked_time_tokens = max(1, min(time_tokens, (masked_frames + tubelet_size - 1) // tubelet_size))
        context_length = (time_tokens - masked_time_tokens) * patch_count
        if context_length <= 0:
            raise ValueError("temporal_mask_frames masked away all available context tokens")

        context_positions = torch.arange(context_length, device=video.device).unsqueeze(0).repeat(batch_size, 1)
        target_positions = torch.arange(context_length, total_tokens, device=video.device).unsqueeze(0).repeat(batch_size, 1)
        mask_map = torch.zeros((batch_size, time_tokens, grid_height, grid_width), dtype=torch.bool, device=video.device)
        mask_map[:, time_tokens - masked_time_tokens :, :, :] = True

        encoder = self.model["encoder"]
        layer_indices = tuple(int(index) for index in self.config.get("layer_indices", []))
        if not layer_indices:
            raise ValueError(f"{self.display_name} requires non-empty layer_indices")

        video_bcthw = video.permute(0, 2, 1, 3, 4)
        video_bcthw = _normalize_video(
            video_bcthw,
            list(self.config.get("normalize_mean", [0.485, 0.456, 0.406])),
            list(self.config.get("normalize_std", [0.229, 0.224, 0.225])),
        )

        original_out_layers = getattr(encoder, "out_layers", None)
        try:
            encoder.out_layers = list(layer_indices)
            with torch.no_grad():
                layer_outputs = encoder(video_bcthw, masks=[context_positions])
        finally:
            encoder.out_layers = original_out_layers

        if not isinstance(layer_outputs, list) or not layer_outputs:
            raise RuntimeError(f"{self.display_name} did not return layer outputs")

        layer_stack = torch.stack([layer.detach().cpu() for layer in layer_outputs], dim=0)
        context_tokens = layer_stack[-1]
        return {
            "context": context_tokens,
            "layer_tokens": layer_stack,
            "mask_map": mask_map.detach().cpu(),
            "layer_indices": list(layer_indices),
        }


class VJEPA2OfficialAdapter(_OfficialVJEPA2BaseAdapter):
    registry_key = "vjepa2official"
    display_name = "V-JEPA 2 (official repo)"
    official_variant = "vjepa2_vit_large"
    capabilities = AdapterCapabilities(
        supports_attention=False,
        supports_teacher_outputs=False,
        supports_masking=True,
        supports_temporal_tokens=True,
    )

    def encode_target(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward_predictor(batch)
        return ObservationUnit(
            name="target",
            tensor=cache["target"],
            axes=("batch", "target_token", "channel"),
            metadata={"backend": "official_repo", "official_variant": self.official_variant},
        )

    def predict_target(self, batch: AdapterBatch) -> PredictionOutput:
        cache = self._forward_predictor(batch)
        return PredictionOutput(
            prediction=cache["prediction"],
            target=cache["target"],
            residual=cache["residual"],
            uncertainty=cache["uncertainty_map"],
            metadata={"target_positions": cache["target_positions"].tolist()},
        )

    def observe(self, batch: AdapterBatch) -> dict[str, ObservationUnit]:
        cache = self._forward_predictor(batch)
        metadata = {
            "backend": "official_repo",
            "official_variant": self.official_variant,
            "layer_indices": list(cache["layer_indices"]),
            "mask_ratio": float(cache["mask_map"].float().mean()),
        }
        return {
            "context": ObservationUnit(
                name="context",
                tensor=cache["context"],
                axes=("batch", "time_patch", "channel"),
                metadata=metadata,
            ),
            "layer_tokens": ObservationUnit(
                name="layer_tokens",
                tensor=cache["layer_tokens"],
                axes=("layer", "batch", "time_patch", "channel"),
                metadata=metadata | {"depth": int(cache["layer_tokens"].shape[0])},
            ),
            "target": ObservationUnit(
                name="target",
                tensor=cache["target"],
                axes=("batch", "target_token", "channel"),
                metadata=metadata,
            ),
            "prediction": ObservationUnit(
                name="prediction",
                tensor=cache["prediction"],
                axes=("batch", "target_token", "channel"),
                metadata=metadata,
            ),
            "residual": ObservationUnit(
                name="residual",
                tensor=cache["residual"],
                axes=("batch", "target_token", "channel"),
                metadata=metadata,
            ),
            "uncertainty_map": ObservationUnit(
                name="uncertainty_map",
                tensor=cache["uncertainty_map"],
                axes=("batch", "time", "patch_row", "patch_col"),
                metadata=metadata,
            ),
            "mask_map": ObservationUnit(
                name="mask_map",
                tensor=cache["mask_map"],
                axes=("batch", "time", "patch_row", "patch_col"),
                metadata=metadata,
            ),
            "temporal_tokens": ObservationUnit(
                name="temporal_tokens",
                tensor=cache["context"],
                axes=("batch", "time_patch", "channel"),
                metadata=metadata,
            ),
        }

    def _forward_predictor(self, batch: AdapterBatch) -> dict[str, Any]:
        torch = require_torch()
        video = batch.inputs
        if video.ndim != 5:
            raise ValueError(
                f"{self.display_name} expects 5D video input, got shape {tuple(video.shape)}"
            )

        batch_size, frames, _, height, width = video.shape
        patch_size = int(self.config.get("patch_size", 16))
        tubelet_size = int(self.config.get("tubelet_size", 2))
        if frames % tubelet_size != 0:
            raise ValueError(
                f"{self.display_name} requires frame count divisible by tubelet_size "
                f"({frames} vs {tubelet_size})"
            )

        time_tokens = frames // tubelet_size
        grid_height = height // patch_size
        grid_width = width // patch_size
        patch_count = grid_height * grid_width
        total_tokens = time_tokens * patch_count
        if total_tokens <= 0:
            raise ValueError("computed zero official V-JEPA2 tokens from the given input")

        masked_frames = int(self.config.get("temporal_mask_frames", tubelet_size))
        masked_time_tokens = max(
            1,
            min(time_tokens, (masked_frames + tubelet_size - 1) // tubelet_size),
        )
        context_length = (time_tokens - masked_time_tokens) * patch_count
        if context_length <= 0:
            raise ValueError("temporal_mask_frames masked away all available context tokens")

        context_positions = torch.arange(context_length, device=video.device).unsqueeze(0).repeat(
            batch_size, 1
        )
        target_positions = torch.arange(context_length, total_tokens, device=video.device).unsqueeze(
            0
        ).repeat(batch_size, 1)
        mask_map = torch.zeros(
            (batch_size, time_tokens, grid_height, grid_width),
            dtype=torch.bool,
            device=video.device,
        )
        mask_map[:, time_tokens - masked_time_tokens :, :, :] = True

        encoder = self.model["encoder"]
        predictor = self.model["predictor"]
        layer_indices = tuple(int(index) for index in self.config.get("layer_indices", []))
        if not layer_indices:
            raise ValueError(f"{self.display_name} requires non-empty layer_indices")

        video_bcthw = video.permute(0, 2, 1, 3, 4)
        video_bcthw = _normalize_video(
            video_bcthw,
            list(self.config.get("normalize_mean", [0.485, 0.456, 0.406])),
            list(self.config.get("normalize_std", [0.229, 0.224, 0.225])),
        )

        original_out_layers = getattr(encoder, "out_layers", None)
        try:
            encoder.out_layers = list(layer_indices)
            with torch.no_grad():
                layer_outputs = encoder(video_bcthw, masks=[context_positions])
        finally:
            encoder.out_layers = original_out_layers

        if not isinstance(layer_outputs, list) or not layer_outputs:
            raise RuntimeError(f"{self.display_name} did not return layer outputs")

        with torch.no_grad():
            context_tokens = layer_outputs[-1]
            target_tokens = encoder(video_bcthw, masks=[target_positions])
            prediction = predictor(context_tokens, [context_positions], [target_positions])

        if isinstance(prediction, tuple):
            prediction = prediction[0]
        if prediction.shape[-1] != target_tokens.shape[-1]:
            raise ValueError(
                f"{self.display_name} predictor output dim {int(prediction.shape[-1])} "
                f"does not match encoder target dim {int(target_tokens.shape[-1])}"
            )

        residual = prediction - target_tokens
        residual_norm = torch.linalg.vector_norm(residual, dim=-1)
        target_flat_positions = target_positions[0]
        uncertainty_map = torch.stack(
            [
                scatter_patch_scores(
                    mask_map[batch_index].reshape(time_tokens, -1),
                    target_flat_positions,
                    residual_norm[batch_index],
                ).reshape(time_tokens, grid_height, grid_width)
                for batch_index in range(batch_size)
            ],
            dim=0,
        )

        layer_stack = torch.stack([layer.detach().cpu() for layer in layer_outputs], dim=0)
        return {
            "context": context_tokens.detach().cpu(),
            "layer_tokens": layer_stack,
            "target": target_tokens.detach().cpu(),
            "prediction": prediction.detach().cpu(),
            "residual": residual.detach().cpu(),
            "uncertainty_map": uncertainty_map.detach().cpu(),
            "mask_map": mask_map.detach().cpu(),
            "target_positions": target_flat_positions.detach().cpu(),
            "layer_indices": list(layer_indices),
        }


class VJEPA21Adapter(_OfficialVJEPA2BaseAdapter):
    registry_key = "vjepa21"
    display_name = "V-JEPA 2.1 (official repo)"
    official_variant = "vjepa2_1_vit_large_384"
