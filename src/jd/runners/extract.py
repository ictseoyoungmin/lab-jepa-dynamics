from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any, Mapping

from jd.adapters import get_adapter_class
from jd.adapters.base import AdapterBatch, ObservationUnit
from jd.data.loaders import load_sample_tensor, resolve_sample_path
from jd.metrics.cka import linear_cka
from jd.metrics.collapse import anisotropy_score, collapse_score
from jd.metrics.geometry import (
    cosine_similarity_trajectory,
    effective_rank,
    feature_norm_drift,
    singular_value_spectrum,
)
from jd.metrics.predictive import residual_norm
from jd.types import RunArtifact, RunnerResult
from jd.utils.config import default_model_config_path, load_yaml_config, resolve_checkpoint_source
from jd.utils.deps import require_torch
from jd.utils.io import make_run_dir, write_json
from jd.viz.reports import render_run_report


def _to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _tensor_to_shape_map(observations: dict[str, ObservationUnit]) -> dict[str, list[int]]:
    shape_map: dict[str, list[int]] = {}
    for key, observation in observations.items():
        tensor = observation.tensor
        if hasattr(tensor, "shape"):
            shape_map[key] = list(tensor.shape)
    return shape_map


def _compute_repr_metrics(observations: dict[str, ObservationUnit]) -> dict[str, object]:
    torch = require_torch()
    layer_tokens = observations["layer_tokens"].tensor
    context = observations["context"].tensor
    metrics = {
        "token_count": int(context.shape[1]),
        "channel_dim": int(context.shape[-1]),
        "feature_norm_drift": feature_norm_drift(layer_tokens).tolist(),
        "cosine_trajectory": cosine_similarity_trajectory(layer_tokens).tolist(),
        "effective_rank": float(effective_rank(context)),
        "anisotropy": float(anisotropy_score(context)),
        "collapse_score": float(collapse_score(context)),
        "top_singular_values": singular_value_spectrum(context)[:8].tolist(),
    }
    if layer_tokens.shape[0] >= 2:
        metrics["first_last_linear_cka"] = float(linear_cka(layer_tokens[0], layer_tokens[-1]))
    else:
        metrics["first_last_linear_cka"] = float(torch.tensor(1.0))
    attention = observations.get("attention")
    if attention is not None and hasattr(attention.tensor, "numel") and attention.tensor.numel() > 0:
        cls_attention = attention.tensor[-1, :, :, 0, 1:]
        metrics["last_layer_cls_attention_mean"] = float(cls_attention.mean())
        metrics["last_layer_cls_attention_max"] = float(cls_attention.max())
    return metrics


def _compute_predictor_metrics(observations: dict[str, ObservationUnit]) -> dict[str, object]:
    torch = require_torch()
    prediction = observations["prediction"].tensor
    target = observations["target"].tensor
    residual = observations["residual"].tensor
    residual_scores = residual_norm(prediction, target)
    metrics = {
        "target_token_count": int(target.shape[1]),
        "mean_residual_norm": float(residual_scores.mean()),
        "max_residual_norm": float(residual_scores.max()),
        "prediction_dim": int(prediction.shape[-1]),
    }
    mask_map = observations.get("mask_map")
    if mask_map is not None:
        mask_ratio = float(mask_map.tensor.float().mean())
        metrics["mask_ratio"] = mask_ratio
        metrics["context_ratio"] = 1.0 - mask_ratio
    uncertainty_map = observations.get("uncertainty_map")
    if uncertainty_map is not None:
        metrics["uncertainty_mean"] = float(uncertainty_map.tensor.mean())
        metrics["uncertainty_max"] = float(uncertainty_map.tensor.max())
        metrics["uncertainty_nonzero"] = int(torch.count_nonzero(uncertainty_map.tensor))
    return metrics


def _save_tensors(run_dir: Path, observations: dict[str, ObservationUnit]) -> Path:
    torch = require_torch()
    payload = {key: observation.tensor for key, observation in observations.items()}
    tensor_path = run_dir / "tensors.pt"
    torch.save(payload, tensor_path)
    return tensor_path


def execute_extract(
    *,
    model_name: str,
    checkpoint_source: str | Path | None,
    data_path: str | Path,
    analysis: str,
    output_dir: Path,
    model_config_path: Path | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    run_stem: str | None = None,
) -> RunnerResult:
    adapter_cls = get_adapter_class(model_name)
    config_path = model_config_path or default_model_config_path(model_name)
    base_model_config = load_yaml_config(config_path)
    resolved_checkpoint = resolve_checkpoint_source(model_name, checkpoint_source, base_model_config)
    model_config = dict(base_model_config)
    model_config.update(dict(config_overrides or {}))
    run_dir = make_run_dir(output_dir, run_stem or f"{model_name}_{analysis}")
    manifest = {
        "command": "extract",
        "model": model_name,
        "adapter": adapter_cls.display_name,
        "analysis": analysis,
        "checkpoint": str(resolved_checkpoint),
        "data": str(Path(data_path)),
        "model_config": str(config_path) if config_path else None,
        "config_overrides": _to_jsonable(dict(config_overrides or {})),
        "capabilities": {
            "supports_attention": adapter_cls.capabilities.supports_attention,
            "supports_teacher_outputs": adapter_cls.capabilities.supports_teacher_outputs,
            "supports_temporal_tokens": adapter_cls.capabilities.supports_temporal_tokens,
            "supports_masking": adapter_cls.capabilities.supports_masking,
        },
        "observation_units": adapter_cls.list_observation_units(),
    }
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)
    artifacts = [RunArtifact(kind="manifest", path=manifest_path)]

    try:
        adapter = adapter_cls.from_checkpoint(resolved_checkpoint, config=model_config)
        sample_path = resolve_sample_path(Path(data_path))
        inputs = load_sample_tensor(
            sample_path,
            image_size=adapter.config.get("image_size"),
            num_frames=adapter.config.get("num_frames"),
        )
        observations = adapter.observe(
            AdapterBatch(inputs=inputs, metadata={"sample_path": str(sample_path)})
        )
        if analysis == "repr":
            metrics = _compute_repr_metrics(observations)
        elif analysis == "predictor":
            metrics = _compute_predictor_metrics(observations)
        else:
            metrics = {}
        tensor_path = _save_tensors(run_dir, observations)
        metadata = {
            "status": "ok",
            "run_dir": str(run_dir),
            "sample_path": str(sample_path),
            "sample_shape": list(inputs.shape),
            "tensor_shapes": _tensor_to_shape_map(observations),
            "adapter_config": _to_jsonable(dict(adapter.config)),
            "checkpoint_info": _to_jsonable(dict(adapter.checkpoint_info)),
            "resolved_checkpoint_source": str(resolved_checkpoint),
        }
        metadata_path = run_dir / "metadata.json"
        metrics_path = run_dir / "metrics.json"
        write_json(metadata_path, metadata)
        write_json(metrics_path, _to_jsonable(metrics))
        report_path = render_run_report(run_dir)
        artifacts.extend(
            [
                RunArtifact(kind="metadata", path=metadata_path),
                RunArtifact(kind="metrics", path=metrics_path),
                RunArtifact(kind="tensors", path=tensor_path),
                RunArtifact(kind="report", path=report_path),
            ]
        )
        summary = f"Completed {model_name} extract run at {run_dir}"
        result_metadata = manifest | metadata | {"metrics": metrics}
    except Exception as exc:
        metadata = {
            "status": "blocked",
            "run_dir": str(run_dir),
            "error": str(exc),
            "resolved_checkpoint_source": str(resolved_checkpoint),
        }
        metadata_path = run_dir / "metadata.json"
        write_json(metadata_path, metadata)
        report_path = render_run_report(run_dir)
        artifacts.extend(
            [
                RunArtifact(kind="metadata", path=metadata_path),
                RunArtifact(kind="report", path=report_path),
            ]
        )
        summary = f"Prepared {model_name} extract run at {run_dir}, but execution is blocked"
        result_metadata = manifest | metadata
    return RunnerResult(
        command="extract",
        summary=summary,
        artifacts=artifacts,
        metadata=_to_jsonable(result_metadata),
    )


def run_extract(args: Namespace) -> RunnerResult:
    return execute_extract(
        model_name=args.model,
        checkpoint_source=args.ckpt,
        data_path=args.data,
        analysis=args.analysis,
        output_dir=args.output_dir,
        model_config_path=args.model_config,
    )
