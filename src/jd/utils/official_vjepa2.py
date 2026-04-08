from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from jd.utils.deps import require_module, require_torch


@dataclass(frozen=True, slots=True)
class OfficialVJEPA2Spec:
    variant: str
    image_size: int
    patch_size: int
    tubelet_size: int
    num_frames: int
    embed_dim: int
    depth: int
    num_heads: int
    predictor_embed_dim: int
    predictor_depth: int
    predictor_num_mask_tokens: int
    checkpoint_key_candidates: tuple[str, ...]
    layer_indices: tuple[int, ...]


OFFICIAL_VJEPA2_SPECS: dict[str, OfficialVJEPA2Spec] = {
    "vjepa2_vit_large": OfficialVJEPA2Spec(
        variant="vjepa2_vit_large",
        image_size=256,
        patch_size=16,
        tubelet_size=2,
        num_frames=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        predictor_embed_dim=384,
        predictor_depth=12,
        predictor_num_mask_tokens=10,
        checkpoint_key_candidates=("target_encoder", "encoder"),
        layer_indices=(5, 11, 17, 23),
    ),
    "vjepa2_1_vit_large_384": OfficialVJEPA2Spec(
        variant="vjepa2_1_vit_large_384",
        image_size=384,
        patch_size=16,
        tubelet_size=2,
        num_frames=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        predictor_embed_dim=384,
        predictor_depth=12,
        predictor_num_mask_tokens=8,
        checkpoint_key_candidates=("ema_encoder", "target_encoder", "encoder"),
        layer_indices=(5, 11, 17, 23),
    ),
}


@contextmanager
def _prepended_sys_path(path: Path) -> Iterator[None]:
    path_str = str(path.resolve())
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        try:
            sys.path.remove(path_str)
        except ValueError:
            pass


def official_vjepa2_spec(variant: str) -> OfficialVJEPA2Spec:
    try:
        return OFFICIAL_VJEPA2_SPECS[variant]
    except KeyError as exc:
        available = ", ".join(sorted(OFFICIAL_VJEPA2_SPECS))
        raise KeyError(f"unknown official V-JEPA2 variant '{variant}'. available: {available}") from exc


def ensure_official_vjepa2_dependencies() -> None:
    require_module("timm", "pip install timm")
    require_module("einops", "pip install einops")


def resolve_official_repo_path(config: dict[str, Any] | None = None) -> Path:
    payload = dict(config or {})
    repo_path = Path(payload.get("official_repo_path", ".github/vjepa2"))
    if not repo_path.exists():
        raise FileNotFoundError(f"official V-JEPA2 repo path not found: {repo_path}")
    return repo_path


def load_official_vjepa2_bundle(
    checkpoint_path: str | Path,
    *,
    variant: str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    torch = require_torch()
    payload = dict(config or {})
    repo_path = resolve_official_repo_path(payload)
    ensure_official_vjepa2_dependencies()
    spec = official_vjepa2_spec(variant)

    runtime_num_frames = int(payload.get("num_frames", spec.num_frames))
    runtime_tubelet_size = int(payload.get("tubelet_size", spec.tubelet_size))

    with _prepended_sys_path(repo_path):
        backbones = importlib.import_module("src.hub.backbones")
        builder = getattr(backbones, spec.variant)
        encoder, predictor = builder(
            pretrained=False,
            num_frames=runtime_num_frames,
            tubelet_size=runtime_tubelet_size,
        )
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        checkpoint_key = None
        for candidate in payload.get("checkpoint_key_candidates", spec.checkpoint_key_candidates):
            if candidate in checkpoint:
                checkpoint_key = str(candidate)
                break
        if checkpoint_key is None:
            available = ", ".join(sorted(checkpoint))
            expected = ", ".join(spec.checkpoint_key_candidates)
            raise KeyError(
                f"checkpoint {checkpoint_path} did not contain a supported encoder key "
                f"(expected one of: {expected}; available keys: {available})"
            )
        if "predictor" not in checkpoint:
            available = ", ".join(sorted(checkpoint))
            raise KeyError(
                f"checkpoint {checkpoint_path} did not contain a predictor state dict "
                f"(available keys: {available})"
            )

        clean_key = getattr(backbones, "_clean_backbone_key")
        encoder_state = clean_key(dict(checkpoint[checkpoint_key]))
        predictor_state = clean_key(dict(checkpoint["predictor"]))
        encoder_result = encoder.load_state_dict(encoder_state, strict=False)
        predictor_result = predictor.load_state_dict(predictor_state, strict=False)
        predictor_proj_weight = predictor_state.get("predictor_proj.weight")
        predictor_proj_context_weight = predictor_state.get("predictor_proj_context.weight")

    merged_config = {
        "backend": "official_repo",
        "official_repo_path": str(repo_path),
        "official_variant": spec.variant,
        "checkpoint_key": checkpoint_key,
        "image_size": spec.image_size,
        "patch_size": spec.patch_size,
        "tubelet_size": runtime_tubelet_size,
        "num_frames": runtime_num_frames,
        "embed_dim": spec.embed_dim,
        "depth": spec.depth,
        "num_heads": spec.num_heads,
        "predictor_hidden_dim": spec.predictor_embed_dim,
        "predictor_depth": spec.predictor_depth,
        "predictor_num_mask_tokens": spec.predictor_num_mask_tokens,
        "predictor_output_dim": (
            int(predictor_proj_weight.shape[0])
            if predictor_proj_weight is not None and hasattr(predictor_proj_weight, "shape")
            else spec.embed_dim
        ),
        "predictor_context_output_dim": (
            int(predictor_proj_context_weight.shape[0])
            if predictor_proj_context_weight is not None and hasattr(predictor_proj_context_weight, "shape")
            else None
        ),
        "layer_indices": list(payload.get("layer_indices", spec.layer_indices)),
        "normalize_mean": payload.get("normalize_mean", [0.485, 0.456, 0.406]),
        "normalize_std": payload.get("normalize_std", [0.229, 0.224, 0.225]),
    }
    merged_config.update(payload)

    checkpoint_info = {
        "checkpoint_path": str(checkpoint_path),
        "backend": "official_repo",
        "official_variant": spec.variant,
        "checkpoint_key": checkpoint_key,
        "available_checkpoint_keys": sorted(checkpoint),
        "encoder_load_info": {
            "missing_keys": list(encoder_result.missing_keys),
            "unexpected_keys": list(encoder_result.unexpected_keys),
        },
        "predictor_load_info": {
            "missing_keys": list(predictor_result.missing_keys),
            "unexpected_keys": list(predictor_result.unexpected_keys),
        },
        "predictor_output_dim": merged_config["predictor_output_dim"],
        "predictor_context_output_dim": merged_config["predictor_context_output_dim"],
        "checkpoint_epoch": checkpoint.get("epoch"),
    }

    model_bundle = {
        "encoder": encoder.eval(),
        "predictor": predictor.eval(),
        "spec": spec,
    }
    return model_bundle, merged_config, checkpoint_info
