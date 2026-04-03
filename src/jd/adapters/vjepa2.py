from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from jd.adapters.base import AdapterBatch, AdapterCapabilities, ModelAdapter, ObservationUnit, PredictionOutput
from jd.data.masking import scatter_patch_scores
from jd.utils.deps import require_torch
from jd.utils.hf import (
    configure_hf_environment,
    hf_cache_dir,
    is_hf_repo_id,
    normalize_pretrained_source,
    resolve_torch_dtype,
)


class VJEPA2Adapter(ModelAdapter):
    registry_key = "vjepa2"
    display_name = "V-JEPA 2 / 2.1"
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
    ) -> "VJEPA2Adapter":
        source = normalize_pretrained_source(checkpoint_path)
        if not is_hf_repo_id(source) and not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"unsupported V-JEPA2 source: {checkpoint_path}")
        transformers = __import__("transformers")
        configure_hf_environment()
        config = dict(config or {})
        load_kwargs = {
            "cache_dir": hf_cache_dir(),
            "low_cpu_mem_usage": True,
        }
        torch_dtype = resolve_torch_dtype(config.get("torch_dtype"))
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype
        model = transformers.VJEPA2Model.from_pretrained(source, **load_kwargs).eval()
        hf_config = model.config
        merged_config = {
            "backend": "huggingface",
            "hf_repo_id": source,
            "image_size": int(getattr(hf_config, "crop_size")),
            "patch_size": int(getattr(hf_config, "patch_size")),
            "tubelet_size": int(getattr(hf_config, "tubelet_size")),
            "in_chans": int(getattr(hf_config, "in_chans")),
            "embed_dim": int(getattr(hf_config, "hidden_size")),
            "depth": int(getattr(hf_config, "num_hidden_layers")),
            "num_heads": int(getattr(hf_config, "num_attention_heads")),
            "predictor_hidden_dim": int(getattr(hf_config, "pred_hidden_size")),
            "predictor_depth": int(getattr(hf_config, "pred_num_hidden_layers")),
            "num_frames": int(getattr(hf_config, "frames_per_clip")),
            "temporal_mask_frames": int(config.get("temporal_mask_frames", getattr(hf_config, "tubelet_size"))),
            "torch_dtype": config.get("torch_dtype"),
        }
        merged_config.update(config)
        checkpoint_info = {
            "checkpoint_path": source,
            "backend": "huggingface",
        }
        return cls(model=model, config=merged_config, checkpoint_info=checkpoint_info)

    def encode_context(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="context",
            tensor=cache["context"],
            axes=("batch", "time_patch", "channel"),
            metadata={"backend": "huggingface"},
        )

    def encode_target(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="target",
            tensor=cache["target"],
            axes=("batch", "target_token", "channel"),
            metadata={"backend": "huggingface"},
        )

    def predict_target(self, batch: AdapterBatch) -> PredictionOutput:
        cache = self._forward(batch)
        return PredictionOutput(
            prediction=cache["prediction"],
            target=cache["target"],
            residual=cache["residual"],
            uncertainty=cache["uncertainty_map"],
            metadata={"target_positions": cache["target_positions"].tolist()},
        )

    def get_temporal_tokens(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="temporal_tokens",
            tensor=cache["context"],
            axes=("batch", "time_patch", "channel"),
            metadata={"time_units": "tubelet"},
        )

    def observe(self, batch: AdapterBatch) -> dict[str, ObservationUnit]:
        cache = self._forward(batch)
        return {
            "context": ObservationUnit(
                name="context",
                tensor=cache["context"],
                axes=("batch", "time_patch", "channel"),
                metadata={"backend": "huggingface"},
            ),
            "layer_tokens": ObservationUnit(
                name="layer_tokens",
                tensor=cache["layer_tokens"],
                axes=("layer", "batch", "time_patch", "channel"),
                metadata={"backend": "huggingface"},
            ),
            "target": ObservationUnit(
                name="target",
                tensor=cache["target"],
                axes=("batch", "target_token", "channel"),
                metadata={},
            ),
            "prediction": ObservationUnit(
                name="prediction",
                tensor=cache["prediction"],
                axes=("batch", "target_token", "channel"),
                metadata={},
            ),
            "residual": ObservationUnit(
                name="residual",
                tensor=cache["residual"],
                axes=("batch", "target_token", "channel"),
                metadata={},
            ),
            "uncertainty_map": ObservationUnit(
                name="uncertainty_map",
                tensor=cache["uncertainty_map"],
                axes=("batch", "time", "patch_row", "patch_col"),
                metadata={"time_units": "tubelet"},
            ),
            "mask_map": ObservationUnit(
                name="mask_map",
                tensor=cache["mask_map"],
                axes=("batch", "time", "patch_row", "patch_col"),
                metadata={"mask_ratio": float(cache["mask_map"].float().mean())},
            ),
            "temporal_tokens": ObservationUnit(
                name="temporal_tokens",
                tensor=cache["context"],
                axes=("batch", "time_patch", "channel"),
                metadata={"time_units": "tubelet"},
            ),
        }

    def _forward(self, batch: AdapterBatch) -> dict[str, Any]:
        torch = require_torch()
        video = batch.inputs
        if video.ndim != 5:
            raise ValueError(f"V-JEPA2 expects 5D video input, got shape {tuple(video.shape)}")

        batch_size, frames, _, height, width = video.shape
        patch_size = int(self.config.get("patch_size", 16))
        tubelet_size = int(self.config.get("tubelet_size", 2))
        time_tokens = frames // tubelet_size
        spatial_tokens = (height // patch_size) * (width // patch_size)
        total_tokens = time_tokens * spatial_tokens
        if total_tokens <= 0:
            raise ValueError("computed zero V-JEPA2 tokens from the given input")

        masked_frames = int(self.config.get("temporal_mask_frames", tubelet_size))
        masked_time_tokens = max(1, min(time_tokens, (masked_frames + tubelet_size - 1) // tubelet_size))
        context_length = (time_tokens - masked_time_tokens) * spatial_tokens
        target_start = context_length

        context_positions = torch.arange(context_length, device=video.device).unsqueeze(0).repeat(batch_size, 1)
        target_positions = torch.arange(target_start, total_tokens, device=video.device).unsqueeze(0).repeat(batch_size, 1)

        with torch.no_grad():
            outputs = self.model(
                pixel_values_videos=video,
                context_mask=[context_positions],
                target_mask=[target_positions],
                skip_predictor=False,
                output_hidden_states=True,
            )

        target_hidden = outputs.predictor_output.target_hidden_state
        prediction = outputs.predictor_output.last_hidden_state
        residual = prediction - target_hidden
        residual_norm = torch.linalg.vector_norm(residual, dim=-1)

        grid_height = height // patch_size
        grid_width = width // patch_size
        mask_map = torch.zeros((batch_size, time_tokens, grid_height, grid_width), dtype=torch.bool)
        mask_map[:, time_tokens - masked_time_tokens :, :, :] = True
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

        layer_tokens = torch.stack([layer.detach().cpu() for layer in outputs.hidden_states[1:]], dim=0)
        return {
            "context": outputs.masked_hidden_state.detach().cpu(),
            "layer_tokens": layer_tokens,
            "target": target_hidden.detach().cpu(),
            "prediction": prediction.detach().cpu(),
            "residual": residual.detach().cpu(),
            "uncertainty_map": uncertainty_map.detach().cpu(),
            "mask_map": mask_map.detach().cpu(),
            "target_positions": target_flat_positions.detach().cpu(),
        }
