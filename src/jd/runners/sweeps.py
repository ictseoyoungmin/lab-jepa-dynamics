from __future__ import annotations

import math
from argparse import Namespace
from pathlib import Path
from typing import Any

from jd.runners.extract import execute_extract
from jd.types import RunArtifact, RunnerResult
from jd.utils.config import default_model_config_path, load_yaml_config, resolve_checkpoint_source
from jd.utils.io import make_run_dir, write_json
from jd.viz.reports import render_run_report


def _ratio_tag(value: float) -> str:
    return str(value).replace(".", "p")


def _collect_run_artifacts(result: RunnerResult) -> list[RunArtifact]:
    keep_kinds = {"manifest", "metadata", "metrics", "report"}
    return [artifact for artifact in result.artifacts if artifact.kind in keep_kinds]


def _extract_run_path(result: RunnerResult) -> str | None:
    for artifact in result.artifacts:
        if artifact.kind == "manifest":
            return str(artifact.path.parent)
    return None


def _sweep_summary(entries: list[dict[str, Any]], metric_key: str) -> dict[str, Any]:
    completed = [entry for entry in entries if entry.get("status") == "ok" and metric_key in entry]
    summary: dict[str, Any] = {
        "completed_runs": len(completed),
        "blocked_runs": sum(1 for entry in entries if entry.get("status") != "ok"),
    }
    if not completed:
        return summary

    metric_values = [float(entry[metric_key]) for entry in completed]
    best_entry = min(completed, key=lambda item: float(item[metric_key]))
    worst_entry = max(completed, key=lambda item: float(item[metric_key]))
    summary.update(
        {
            f"{metric_key}_mean": sum(metric_values) / len(metric_values),
            f"best_{metric_key}": float(best_entry[metric_key]),
            f"best_run": best_entry.get("run_dir"),
            f"worst_{metric_key}": float(worst_entry[metric_key]),
            f"worst_run": worst_entry.get("run_dir"),
        }
    )
    return summary


def _mask_overrides(model: str, ratio: float, base_config: dict[str, Any]) -> dict[str, Any]:
    if model == "ijepa":
        return {"mask_ratio": float(ratio)}

    num_frames = int(base_config.get("num_frames", 1))
    if model == "vjepa2":
        tubelet_size = int(base_config.get("tubelet_size", 2))
        time_tokens = max(1, num_frames // max(1, tubelet_size))
        masked_time_tokens = max(1, min(time_tokens, math.ceil(time_tokens * ratio)))
        temporal_mask_frames = masked_time_tokens * tubelet_size
        return {
            "requested_mask_ratio": float(ratio),
            "temporal_mask_frames": temporal_mask_frames,
        }

    temporal_mask_frames = max(1, min(num_frames, math.ceil(num_frames * ratio)))
    return {
        "requested_mask_ratio": float(ratio),
        "temporal_mask_frames": temporal_mask_frames,
    }


def _temporal_overrides(model: str, horizon: int, base_config: dict[str, Any]) -> dict[str, Any]:
    if model == "vjepa2":
        tubelet_size = int(base_config.get("tubelet_size", 2))
        num_frames = int(base_config.get("num_frames", horizon))
        aligned_horizon = max(tubelet_size, math.ceil(horizon / max(1, tubelet_size)) * tubelet_size)
        temporal_mask_frames = min(num_frames, aligned_horizon)
        return {
            "requested_temporal_horizon": int(horizon),
            "temporal_mask_frames": temporal_mask_frames,
        }

    num_frames = int(base_config.get("num_frames", horizon))
    temporal_mask_frames = max(1, min(num_frames, int(horizon)))
    return {
        "requested_temporal_horizon": int(horizon),
        "temporal_mask_frames": temporal_mask_frames,
    }


def run_mask_sweep(args: Namespace) -> RunnerResult:
    config_path = args.model_config or default_model_config_path(args.model)
    base_config = load_yaml_config(config_path)
    resolved_checkpoint = resolve_checkpoint_source(args.model, args.ckpt, base_config)
    run_dir = make_run_dir(args.output_dir, f"{args.model}_mask_sweep")
    child_root = run_dir / "runs"
    manifest = {
        "command": "sweep-mask",
        "model": args.model,
        "analysis": args.analysis,
        "checkpoint": str(resolved_checkpoint),
        "data": str(Path(args.data)),
        "model_config": str(config_path) if config_path else None,
        "ratios": list(args.ratios),
    }

    run_entries: list[dict[str, Any]] = []
    artifacts = [RunArtifact(kind="manifest", path=run_dir / "manifest.json")]
    write_json(run_dir / "manifest.json", manifest)

    for ratio in args.ratios:
        overrides = _mask_overrides(args.model, float(ratio), base_config)
        result = execute_extract(
            model_name=args.model,
            checkpoint_source=resolved_checkpoint,
            data_path=args.data,
            analysis=args.analysis,
            output_dir=child_root,
            model_config_path=config_path,
            config_overrides=overrides,
            run_stem=f"{args.model}_{args.analysis}_mask_{_ratio_tag(float(ratio))}",
        )
        artifacts.extend(_collect_run_artifacts(result))
        metrics = result.metadata.get("metrics", {})
        entry = {
            "ratio": float(ratio),
            "status": result.metadata.get("status", "blocked"),
            "run_dir": _extract_run_path(result),
            "effective_mask_ratio": metrics.get("mask_ratio"),
            "mean_residual_norm": metrics.get("mean_residual_norm"),
            "uncertainty_mean": metrics.get("uncertainty_mean"),
            "overrides": overrides,
        }
        if entry["status"] != "ok":
            entry["error"] = result.metadata.get("error")
        run_entries.append(entry)

    metadata = {
        "status": "ok" if all(entry["status"] == "ok" for entry in run_entries) else "partial",
        "message": "Mask sweep executed through child extract runs.",
        "runs": run_entries,
    }
    metrics = _sweep_summary(run_entries, "mean_residual_norm")
    metadata_path = run_dir / "metadata.json"
    metrics_path = run_dir / "metrics.json"
    write_json(metadata_path, metadata)
    write_json(metrics_path, metrics)
    report_path = render_run_report(run_dir)
    artifacts.extend(
        [
            RunArtifact(kind="metadata", path=metadata_path),
            RunArtifact(kind="metrics", path=metrics_path),
            RunArtifact(kind="report", path=report_path),
        ]
    )
    return RunnerResult(
        command="sweep-mask",
        summary=f"Executed {args.model} mask sweep at {run_dir}",
        artifacts=artifacts,
        metadata=manifest | metadata | {"metrics": metrics, "report": str(report_path)},
    )


def run_temporal_sweep(args: Namespace) -> RunnerResult:
    config_path = args.model_config or default_model_config_path(args.model)
    base_config = load_yaml_config(config_path)
    resolved_checkpoint = resolve_checkpoint_source(args.model, args.ckpt, base_config)
    run_dir = make_run_dir(args.output_dir, f"{args.model}_temporal_sweep")
    child_root = run_dir / "runs"
    manifest = {
        "command": "temporal",
        "model": args.model,
        "analysis": args.analysis,
        "checkpoint": str(resolved_checkpoint),
        "video": str(Path(args.video)),
        "model_config": str(config_path) if config_path else None,
        "horizons": list(args.horizons),
    }

    run_entries: list[dict[str, Any]] = []
    artifacts = [RunArtifact(kind="manifest", path=run_dir / "manifest.json")]
    write_json(run_dir / "manifest.json", manifest)

    for horizon in args.horizons:
        overrides = _temporal_overrides(args.model, int(horizon), base_config)
        result = execute_extract(
            model_name=args.model,
            checkpoint_source=resolved_checkpoint,
            data_path=args.video,
            analysis=args.analysis,
            output_dir=child_root,
            model_config_path=config_path,
            config_overrides=overrides,
            run_stem=f"{args.model}_{args.analysis}_horizon_{int(horizon)}",
        )
        artifacts.extend(_collect_run_artifacts(result))
        metrics = result.metadata.get("metrics", {})
        entry = {
            "horizon": int(horizon),
            "status": result.metadata.get("status", "blocked"),
            "run_dir": _extract_run_path(result),
            "effective_mask_ratio": metrics.get("mask_ratio"),
            "mean_residual_norm": metrics.get("mean_residual_norm"),
            "uncertainty_mean": metrics.get("uncertainty_mean"),
            "overrides": overrides,
        }
        if entry["status"] != "ok":
            entry["error"] = result.metadata.get("error")
        run_entries.append(entry)

    metadata = {
        "status": "ok" if all(entry["status"] == "ok" for entry in run_entries) else "partial",
        "message": "Temporal sweep executed through child extract runs.",
        "runs": run_entries,
    }
    metrics = _sweep_summary(run_entries, "mean_residual_norm")
    metadata_path = run_dir / "metadata.json"
    metrics_path = run_dir / "metrics.json"
    write_json(metadata_path, metadata)
    write_json(metrics_path, metrics)
    report_path = render_run_report(run_dir)
    artifacts.extend(
        [
            RunArtifact(kind="metadata", path=metadata_path),
            RunArtifact(kind="metrics", path=metrics_path),
            RunArtifact(kind="report", path=report_path),
        ]
    )
    return RunnerResult(
        command="temporal",
        summary=f"Executed {args.model} temporal sweep at {run_dir}",
        artifacts=artifacts,
        metadata=manifest | metadata | {"metrics": metrics, "report": str(report_path)},
    )
