from __future__ import annotations

import os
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
from jd.backbones import IJEPAImageModel, build_ijepa_config, ijepa_config_asdict
from jd.data.masking import (
    apply_patch_mask,
    build_center_block_mask,
    mask_indices_from_map,
    scatter_patch_scores,
)
from jd.utils.deps import require_torch
from jd.utils.hf import (
    configure_hf_environment,
    hf_cache_dir,
    is_hf_repo_id,
    normalize_pretrained_source,
    resolve_torch_dtype,
)


STRIPPED_PREFIXES = ("module.",)


@dataclass(slots=True)
class IJEPAForwardCache:
    context_tokens: Any
    context_patch_tokens: Any
    layer_tokens: list[Any] = field(default_factory=list)
    target_tokens: Any = None
    prediction_tokens: Any = None
    residual_tokens: Any = None
    uncertainty_map: Any = None
    mask_map: Any = None
    target_indices: Any = None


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
    prefix = _strip_prefixes(prefix)
    state: dict[str, Any] = {}
    for key, value in root_state.items():
        candidate = _strip_prefixes(key)
        if candidate.startswith(prefix):
            state[candidate[len(prefix) :]] = value
    return state


def _load_ijepa_state(checkpoint: Any) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    root_state = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(root_state, dict):
        root_state = checkpoint if isinstance(checkpoint, dict) else None
    if root_state is None:
        raise ValueError("checkpoint did not contain a supported state dict")

    encoder_state = _extract_named_state(checkpoint, ("encoder", "context_encoder", "student_encoder"))
    target_state = _extract_named_state(checkpoint, ("target_encoder", "target"))
    predictor_state = _extract_named_state(checkpoint, ("predictor",))

    if encoder_state is None:
        encoder_state = _split_prefixed_state(root_state, "encoder.")
    if target_state is None:
        target_state = _split_prefixed_state(root_state, "target_encoder.")
    if predictor_state is None:
        predictor_state = _split_prefixed_state(root_state, "predictor.")

    if not encoder_state:
        raise ValueError("could not resolve an I-JEPA encoder state dict from the checkpoint")
    if not predictor_state:
        raise ValueError("could not resolve an I-JEPA predictor state dict from the checkpoint")
    return encoder_state, target_state or None, predictor_state


def _cached_safetensor_sizes(repo_id: str) -> list[int]:
    cache_root = Path(hf_cache_dir()) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not cache_root.exists():
        return []
    return [path.stat().st_size for path in cache_root.rglob("*.safetensors") if path.is_file()]


class IJEPAAdapter(ModelAdapter):
    registry_key = "ijepa"
    display_name = "I-JEPA"
    modality = "image"
    capabilities = AdapterCapabilities(
        supports_attention=False,
        supports_teacher_outputs=False,
        supports_masking=True,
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
    ) -> "IJEPAAdapter":
        source = normalize_pretrained_source(checkpoint_path)
        if is_hf_repo_id(source):
            return cls._from_hf_repo(source, config=config)
        torch = require_torch()
        config = dict(config or {})
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        encoder_state, target_state, predictor_state = _load_ijepa_state(checkpoint)
        model_config = build_ijepa_config(encoder_state, predictor_state=predictor_state, overrides=config)
        model = IJEPAImageModel(model_config).eval()
        load_info = model.load_pretrained(encoder_state, target_state, predictor_state)
        checkpoint_info = {
            "checkpoint_path": str(checkpoint_path),
            "backbone_config": ijepa_config_asdict(model_config),
            "load_info": load_info,
            "has_target_encoder": target_state is not None,
        }
        merged_config = ijepa_config_asdict(model_config)
        merged_config.update(config)
        return cls(model=model, config=merged_config, checkpoint_info=checkpoint_info)

    @classmethod
    def _from_hf_repo(
        cls,
        repo_id: str,
        config: Mapping[str, Any] | None = None,
    ) -> "IJEPAAdapter":
        transformers = __import__("transformers")
        configure_hf_environment()
        config = dict(config or {})
        if os.name == "nt" and not bool(config.get("allow_unstable_hf_load", False)):
            safetensor_sizes = _cached_safetensor_sizes(repo_id)
            if any(size >= 2_000_000_000 for size in safetensor_sizes):
                raise RuntimeError(
                    "cached I-JEPA weights are present, but this checkpoint is stored as a "
                    "single safetensors file larger than 2 GB. On the current Windows host "
                    "that path hard-aborts before Python can recover. Increase the paging "
                    "file or set allow_unstable_hf_load=true to force a direct load attempt."
                )
        load_kwargs = {
            "cache_dir": hf_cache_dir(),
            "use_mask_token": True,
            "low_cpu_mem_usage": True,
        }
        torch_dtype = resolve_torch_dtype(config.get("torch_dtype"))
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype
        hf_device_map = config.get("hf_device_map")
        if hf_device_map not in {None, "", "null"}:
            load_kwargs["device_map"] = hf_device_map
        hf_max_memory = config.get("hf_max_memory")
        if isinstance(hf_max_memory, dict) and hf_max_memory:
            load_kwargs["max_memory"] = hf_max_memory
        hf_offload_folder = config.get("hf_offload_folder")
        if hf_offload_folder not in {None, "", "null"}:
            load_kwargs["offload_folder"] = str(Path(hf_offload_folder))
            load_kwargs["offload_state_dict"] = bool(config.get("hf_offload_state_dict", True))
            Path(load_kwargs["offload_folder"]).mkdir(parents=True, exist_ok=True)
        try:
            model = transformers.IJepaModel.from_pretrained(repo_id, **load_kwargs).eval()
        except OSError as exc:
            message = str(exc)
            if "1455" in message or "paging file" in message.lower() or "페이징 파일" in message:
                raise RuntimeError(
                    "cached I-JEPA weights are present, but this Windows host cannot memory-map "
                    "the safetensors checkpoint because the paging file is too small. "
                    "Increase the pagefile or rerun on a machine with more virtual memory."
                ) from exc
            raise
        hf_config = model.config
        merged_config = {
            "backend": "huggingface",
            "hf_repo_id": repo_id,
            "image_size": int(getattr(hf_config, "image_size")),
            "patch_size": int(getattr(hf_config, "patch_size")),
            "in_chans": int(getattr(hf_config, "num_channels")),
            "embed_dim": int(getattr(hf_config, "hidden_size")),
            "depth": int(getattr(hf_config, "num_hidden_layers")),
            "num_heads": int(getattr(hf_config, "num_attention_heads")),
            "mlp_ratio": float(getattr(hf_config, "intermediate_size") / getattr(hf_config, "hidden_size")),
            "mask_ratio": float(config.get("mask_ratio", 0.25)),
            "torch_dtype": config.get("torch_dtype"),
            "hf_device_map": hf_device_map,
            "hf_max_memory": hf_max_memory,
            "hf_offload_folder": hf_offload_folder,
        }
        merged_config.update(config)
        checkpoint_info = {
            "checkpoint_path": repo_id,
            "backend": "huggingface",
            "note": "Hugging Face IJepaModel exposes encoder-only weights; predictor residual is a proxy based on masked-vs-unmasked encoder features.",
        }
        return cls(model=model, config=merged_config, checkpoint_info=checkpoint_info)

    def encode_context(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="context",
            tensor=cache.context_patch_tokens,
            axes=("batch", "patch", "channel"),
            metadata={"masked_context": True},
        )

    def encode_target(self, batch: AdapterBatch) -> ObservationUnit:
        cache = self._forward(batch)
        return ObservationUnit(
            name="target",
            tensor=cache.target_tokens,
            axes=("batch", "target_patch", "channel"),
            metadata={"selection": "masked_target_tokens"},
        )

    def predict_target(self, batch: AdapterBatch) -> PredictionOutput:
        cache = self._forward(batch)
        return PredictionOutput(
            prediction=cache.prediction_tokens,
            target=cache.target_tokens,
            residual=cache.residual_tokens,
            uncertainty=cache.uncertainty_map,
            metadata={"target_indices": cache.target_indices.tolist()},
        )

    def get_layer_tokens(self, batch: AdapterBatch) -> list[ObservationUnit]:
        cache = self._forward(batch)
        return [
            ObservationUnit(
                name=f"layer_{index:02d}",
                tensor=tensor,
                axes=("batch", "patch", "channel"),
                metadata={"layer_index": index},
            )
            for index, tensor in enumerate(cache.layer_tokens)
        ]

    def observe(self, batch: AdapterBatch) -> dict[str, ObservationUnit]:
        cache = self._forward(batch)
        torch = require_torch()
        layer_stack = torch.stack(cache.layer_tokens, dim=0) if cache.layer_tokens else torch.empty(0)
        return {
            "context": ObservationUnit(
                name="context",
                tensor=cache.context_patch_tokens,
                axes=("batch", "patch", "channel"),
                metadata={"masked_context": True},
            ),
            "layer_tokens": ObservationUnit(
                name="layer_tokens",
                tensor=layer_stack,
                axes=("layer", "batch", "patch", "channel"),
                metadata={"depth": len(cache.layer_tokens)},
            ),
            "target": ObservationUnit(
                name="target",
                tensor=cache.target_tokens,
                axes=("batch", "target_patch", "channel"),
                metadata={"selection": "masked_target_tokens"},
            ),
            "prediction": ObservationUnit(
                name="prediction",
                tensor=cache.prediction_tokens,
                axes=("batch", "target_patch", "channel"),
                metadata={"predictor": "context_summary_plus_position"},
            ),
            "residual": ObservationUnit(
                name="residual",
                tensor=cache.residual_tokens,
                axes=("batch", "target_patch", "channel"),
                metadata={},
            ),
            "uncertainty_map": ObservationUnit(
                name="uncertainty_map",
                tensor=cache.uncertainty_map,
                axes=("batch", "patch_row", "patch_col"),
                metadata={},
            ),
            "mask_map": ObservationUnit(
                name="mask_map",
                tensor=cache.mask_map,
                axes=("batch", "patch_row", "patch_col"),
                metadata={"mask_ratio": float(cache.mask_map.float().mean())},
            ),
        }

    def _forward(self, batch: AdapterBatch) -> IJEPAForwardCache:
        if self.config.get("backend") == "huggingface":
            return self._forward_hf(batch)
        torch = require_torch()
        inputs = batch.inputs
        _, _, height, width = inputs.shape
        patch_size = int(self.config.get("patch_size", 16))
        grid_height = height // patch_size
        grid_width = width // patch_size

        if batch.masks is not None:
            mask_map = batch.masks.bool()
            if mask_map.ndim == 2:
                mask_map = mask_map.unsqueeze(0)
        else:
            single_mask = build_center_block_mask(
                grid_height=grid_height,
                grid_width=grid_width,
                mask_ratio=float(self.config.get("mask_ratio", 0.25)),
                block_height=self.config.get("target_block_height"),
                block_width=self.config.get("target_block_width"),
            )
            mask_map = single_mask.unsqueeze(0).expand(inputs.shape[0], -1, -1)

        target_indices = mask_indices_from_map(mask_map[0])
        expanded_indices = target_indices.unsqueeze(0).expand(inputs.shape[0], -1)
        masked_inputs = apply_patch_mask(inputs, mask_map[0], patch_size=patch_size)

        with torch.no_grad():
            context_outputs = self.model.encode_context(masked_inputs)
            target_outputs = self.model.encode_target(inputs)
            prediction_tokens = self.model.predict(context_outputs["patch_tokens"], expanded_indices)

        target_tokens = target_outputs["patch_tokens"][:, target_indices]
        residual_tokens = prediction_tokens - target_tokens
        residual_norm = torch.linalg.vector_norm(residual_tokens, dim=-1)
        uncertainty_map = torch.stack(
            [
                scatter_patch_scores(mask_map[batch_index], target_indices, residual_norm[batch_index])
                for batch_index in range(inputs.shape[0])
            ],
            dim=0,
        )

        return IJEPAForwardCache(
            context_tokens=context_outputs["tokens"].detach().cpu(),
            context_patch_tokens=context_outputs["patch_tokens"].detach().cpu(),
            layer_tokens=[layer[:, 1:].detach().cpu() for layer in context_outputs["layer_tokens"]],
            target_tokens=target_tokens.detach().cpu(),
            prediction_tokens=prediction_tokens.detach().cpu(),
            residual_tokens=residual_tokens.detach().cpu(),
            uncertainty_map=uncertainty_map.detach().cpu(),
            mask_map=mask_map.detach().cpu(),
            target_indices=target_indices.detach().cpu(),
        )

    def _forward_hf(self, batch: AdapterBatch) -> IJEPAForwardCache:
        torch = require_torch()
        inputs = batch.inputs
        _, _, height, width = inputs.shape
        patch_size = int(self.config.get("patch_size", 14))
        grid_height = height // patch_size
        grid_width = width // patch_size

        if batch.masks is not None:
            mask_map = batch.masks.bool()
            if mask_map.ndim == 2:
                mask_map = mask_map.unsqueeze(0)
        else:
            single_mask = build_center_block_mask(
                grid_height=grid_height,
                grid_width=grid_width,
                mask_ratio=float(self.config.get("mask_ratio", 0.25)),
            )
            mask_map = single_mask.unsqueeze(0).expand(inputs.shape[0], -1, -1)

        bool_masked_pos = mask_map.reshape(inputs.shape[0], -1)
        target_indices = mask_indices_from_map(mask_map[0])

        with torch.no_grad():
            unmasked = self.model(pixel_values=inputs, output_hidden_states=True)
            masked = self.model(
                pixel_values=inputs,
                bool_masked_pos=bool_masked_pos,
                output_hidden_states=True,
            )

        target_tokens = unmasked.last_hidden_state[:, target_indices]
        prediction_tokens = masked.last_hidden_state[:, target_indices]
        residual_tokens = prediction_tokens - target_tokens
        residual_norm = torch.linalg.vector_norm(residual_tokens, dim=-1)
        uncertainty_map = torch.stack(
            [
                scatter_patch_scores(mask_map[batch_index], target_indices, residual_norm[batch_index])
                for batch_index in range(inputs.shape[0])
            ],
            dim=0,
        )

        return IJEPAForwardCache(
            context_tokens=masked.last_hidden_state.detach().cpu(),
            context_patch_tokens=masked.last_hidden_state.detach().cpu(),
            layer_tokens=[layer.detach().cpu() for layer in masked.hidden_states[1:]],
            target_tokens=target_tokens.detach().cpu(),
            prediction_tokens=prediction_tokens.detach().cpu(),
            residual_tokens=residual_tokens.detach().cpu(),
            uncertainty_map=uncertainty_map.detach().cpu(),
            mask_map=mask_map.detach().cpu(),
            target_indices=target_indices.detach().cpu(),
        )
