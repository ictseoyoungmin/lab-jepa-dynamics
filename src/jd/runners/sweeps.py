from __future__ import annotations

import math
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

from jd.runners.extract import execute_extract, load_adapter_for_extract, load_extract_inputs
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


def _timing_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    durations = [float(entry["wall_time_seconds"]) for entry in entries if entry.get("wall_time_seconds") is not None]
    summary: dict[str, Any] = {
        "child_run_count": len(entries),
        "timed_child_runs": len(durations),
    }
    if not durations:
        return summary
    summary.update(
        {
            "child_wall_time_seconds_sum": round(sum(durations), 3),
            "child_wall_time_seconds_mean": round(sum(durations) / len(durations), 3),
            "fastest_child_wall_time_seconds": round(min(durations), 3),
            "slowest_child_wall_time_seconds": round(max(durations), 3),
        }
    )
    return summary


def _reuse_benefit_summary(reuse_status: dict[str, Any], run_count: int) -> dict[str, Any]:
    repeated_loads_avoided = max(0, int(run_count) - 1)
    adapter_reused = bool(reuse_status.get("adapter_reused"))
    sample_reused = bool(reuse_status.get("sample_reused"))
    return {
        "reuse_mode": "preloaded_once_then_reused" if adapter_reused or sample_reused else "per_child_load",
        "adapter_loads_avoided": repeated_loads_avoided if adapter_reused else 0,
        "sample_loads_avoided": repeated_loads_avoided if sample_reused else 0,
        "reused_child_runs": int(run_count) if adapter_reused or sample_reused else 0,
    }


def _prepare_sweep_resources(
    *,
    model_name: str,
    checkpoint_source: str | Path | None,
    config_path: Path,
    data_path: str | Path,
    reuse_requested: bool,
) -> tuple[dict[str, Any], Any, Any, Any]:
    reuse_status = {
        "reuse_requested": bool(reuse_requested),
        "adapter_reused": False,
        "sample_reused": False,
        "preload_error": None,
        "preload_skipped": not reuse_requested,
    }
    if not reuse_requested:
        reuse_status["preload_wall_time_seconds"] = 0.0
        return reuse_status, None, None, None

    prepared_base_adapter = None
    prepared_sample_path = None
    prepared_inputs = None
    preload_started = time.perf_counter()
    try:
        _, prepared_base_adapter, _, _, _ = load_adapter_for_extract(
            model_name=model_name,
            checkpoint_source=checkpoint_source,
            model_config_path=config_path,
        )
        prepared_sample_path, prepared_inputs = load_extract_inputs(
            adapter=prepared_base_adapter,
            data_path=data_path,
        )
        reuse_status["adapter_reused"] = True
        reuse_status["sample_reused"] = True
    except Exception as exc:
        reuse_status["preload_error"] = str(exc)
    reuse_status["preload_wall_time_seconds"] = round(time.perf_counter() - preload_started, 3)
    return reuse_status, prepared_base_adapter, prepared_sample_path, prepared_inputs


def _benchmark_timing_summary(primary_timing: dict[str, Any], benchmark_timing: dict[str, Any]) -> dict[str, Any]:
    summary = {
        "baseline_mode": "no_reuse_per_child",
        "primary_total_wall_time_seconds": primary_timing.get("total_wall_time_seconds"),
        "benchmark_total_wall_time_seconds": benchmark_timing.get("total_wall_time_seconds"),
        "primary_child_wall_time_seconds_sum": primary_timing.get("child_wall_time_seconds_sum"),
        "benchmark_child_wall_time_seconds_sum": benchmark_timing.get("child_wall_time_seconds_sum"),
    }
    primary_total = primary_timing.get("total_wall_time_seconds")
    benchmark_total = benchmark_timing.get("total_wall_time_seconds")
    if primary_total is not None and benchmark_total is not None:
        delta = round(float(benchmark_total) - float(primary_total), 3)
        summary["total_no_reuse_minus_primary_seconds"] = delta
        summary["faster_mode_total"] = (
            "primary_reuse" if delta > 0 else "no_reuse" if delta < 0 else "tie"
        )
        if float(primary_total) > 0.0:
            summary["total_ratio_no_reuse_over_primary"] = round(float(benchmark_total) / float(primary_total), 3)
    primary_child = primary_timing.get("child_wall_time_seconds_sum")
    benchmark_child = benchmark_timing.get("child_wall_time_seconds_sum")
    if primary_child is not None and benchmark_child is not None:
        child_delta = round(float(benchmark_child) - float(primary_child), 3)
        summary["child_no_reuse_minus_primary_seconds"] = child_delta
        summary["faster_mode_child"] = (
            "primary_reuse" if child_delta > 0 else "no_reuse" if child_delta < 0 else "tie"
        )
        if float(primary_child) > 0.0:
            summary["child_ratio_no_reuse_over_primary"] = round(float(benchmark_child) / float(primary_child), 3)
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
    sweep_started = time.perf_counter()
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
        "no_reuse": bool(getattr(args, "no_reuse", False)),
        "benchmark_no_reuse": bool(getattr(args, "benchmark_no_reuse", False)),
    }

    run_entries: list[dict[str, Any]] = []
    artifacts = [RunArtifact(kind="manifest", path=run_dir / "manifest.json")]
    write_json(run_dir / "manifest.json", manifest)
    reuse_requested = not bool(getattr(args, "no_reuse", False))
    reuse_status, prepared_base_adapter, prepared_sample_path, prepared_inputs = _prepare_sweep_resources(
        model_name=args.model,
        checkpoint_source=resolved_checkpoint,
        config_path=config_path,
        data_path=args.data,
        reuse_requested=reuse_requested,
    )

    for ratio in args.ratios:
        overrides = _mask_overrides(args.model, float(ratio), base_config)
        execution_context = {
            "reused_adapter": prepared_base_adapter is not None,
            "reused_sample": prepared_inputs is not None,
            "reuse_mode": "preloaded_once_then_reused" if prepared_base_adapter is not None else "per_child_load",
            "sweep_parent_run": str(run_dir),
        }
        prepared_adapter = prepared_base_adapter.with_config(overrides) if prepared_base_adapter is not None else None
        child_started = time.perf_counter()
        result = execute_extract(
            model_name=args.model,
            checkpoint_source=resolved_checkpoint,
            data_path=args.data,
            analysis=args.analysis,
            output_dir=child_root,
            model_config_path=config_path,
            config_overrides=overrides,
            run_stem=f"{args.model}_{args.analysis}_mask_{_ratio_tag(float(ratio))}",
            prepared_adapter=prepared_adapter,
            prepared_sample_path=prepared_sample_path,
            prepared_inputs=prepared_inputs,
            execution_context=execution_context,
        )
        wall_time_seconds = round(time.perf_counter() - child_started, 3)
        artifacts.extend(_collect_run_artifacts(result))
        metrics = result.metadata.get("metrics", {})
        entry = {
            "ratio": float(ratio),
            "status": result.metadata.get("status", "blocked"),
            "run_dir": _extract_run_path(result),
            "effective_mask_ratio": metrics.get("mask_ratio"),
            "mean_residual_norm": metrics.get("mean_residual_norm"),
            "uncertainty_mean": metrics.get("uncertainty_mean"),
            "wall_time_seconds": wall_time_seconds,
            "overrides": overrides,
        }
        if entry["status"] != "ok":
            entry["error"] = result.metadata.get("error")
        run_entries.append(entry)

    total_wall_time_seconds = round(time.perf_counter() - sweep_started, 3)
    timing = _timing_summary(run_entries) | {"total_wall_time_seconds": total_wall_time_seconds}
    metadata = {
        "status": "ok" if all(entry["status"] == "ok" for entry in run_entries) else "partial",
        "message": "Mask sweep executed through child extract runs.",
        "reuse_status": reuse_status,
        "timing": timing,
        "reuse_benefit": _reuse_benefit_summary(reuse_status, len(run_entries)),
        "runs": run_entries,
    }
    benchmark_requested = bool(getattr(args, "benchmark_no_reuse", False))
    benchmark_enabled = benchmark_requested and not bool(getattr(args, "no_reuse", False)) and (
        reuse_status.get("adapter_reused") or reuse_status.get("sample_reused")
    )
    if benchmark_enabled:
        benchmark_entries: list[dict[str, Any]] = []
        benchmark_started = time.perf_counter()
        benchmark_child_root = run_dir / "benchmark_runs"
        for ratio in args.ratios:
            overrides = _mask_overrides(args.model, float(ratio), base_config)
            child_started = time.perf_counter()
            result = execute_extract(
                model_name=args.model,
                checkpoint_source=resolved_checkpoint,
                data_path=args.data,
                analysis=args.analysis,
                output_dir=benchmark_child_root,
                model_config_path=config_path,
                config_overrides=overrides,
                run_stem=f"{args.model}_{args.analysis}_mask_{_ratio_tag(float(ratio))}_benchmark_noreuse",
                execution_context={
                    "reused_adapter": False,
                    "reused_sample": False,
                    "reuse_mode": "benchmark_no_reuse",
                    "sweep_parent_run": str(run_dir),
                },
            )
            wall_time_seconds = round(time.perf_counter() - child_started, 3)
            artifacts.extend(_collect_run_artifacts(result))
            metrics = result.metadata.get("metrics", {})
            entry = {
                "ratio": float(ratio),
                "status": result.metadata.get("status", "blocked"),
                "run_dir": _extract_run_path(result),
                "effective_mask_ratio": metrics.get("mask_ratio"),
                "mean_residual_norm": metrics.get("mean_residual_norm"),
                "uncertainty_mean": metrics.get("uncertainty_mean"),
                "wall_time_seconds": wall_time_seconds,
                "overrides": overrides,
            }
            if entry["status"] != "ok":
                entry["error"] = result.metadata.get("error")
            benchmark_entries.append(entry)
        benchmark_timing = _timing_summary(benchmark_entries) | {
            "total_wall_time_seconds": round(time.perf_counter() - benchmark_started, 3)
        }
        metadata["benchmark"] = {
            "status": "ok" if all(entry["status"] == "ok" for entry in benchmark_entries) else "partial",
            "message": "Executed additional no-reuse timing baseline.",
        } | _benchmark_timing_summary(timing, benchmark_timing)
        metadata["benchmark_runs"] = benchmark_entries
    elif benchmark_requested:
        reason = "primary run already uses per-child loading" if bool(getattr(args, "no_reuse", False)) else "reused preload path was unavailable"
        metadata["benchmark"] = {
            "status": "skipped",
            "reason": reason,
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
    sweep_started = time.perf_counter()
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
        "no_reuse": bool(getattr(args, "no_reuse", False)),
        "benchmark_no_reuse": bool(getattr(args, "benchmark_no_reuse", False)),
    }

    run_entries: list[dict[str, Any]] = []
    artifacts = [RunArtifact(kind="manifest", path=run_dir / "manifest.json")]
    write_json(run_dir / "manifest.json", manifest)
    reuse_requested = not bool(getattr(args, "no_reuse", False))
    reuse_status, prepared_base_adapter, prepared_sample_path, prepared_inputs = _prepare_sweep_resources(
        model_name=args.model,
        checkpoint_source=resolved_checkpoint,
        config_path=config_path,
        data_path=args.video,
        reuse_requested=reuse_requested,
    )

    for horizon in args.horizons:
        overrides = _temporal_overrides(args.model, int(horizon), base_config)
        execution_context = {
            "reused_adapter": prepared_base_adapter is not None,
            "reused_sample": prepared_inputs is not None,
            "reuse_mode": "preloaded_once_then_reused" if prepared_base_adapter is not None else "per_child_load",
            "sweep_parent_run": str(run_dir),
        }
        prepared_adapter = prepared_base_adapter.with_config(overrides) if prepared_base_adapter is not None else None
        child_started = time.perf_counter()
        result = execute_extract(
            model_name=args.model,
            checkpoint_source=resolved_checkpoint,
            data_path=args.video,
            analysis=args.analysis,
            output_dir=child_root,
            model_config_path=config_path,
            config_overrides=overrides,
            run_stem=f"{args.model}_{args.analysis}_horizon_{int(horizon)}",
            prepared_adapter=prepared_adapter,
            prepared_sample_path=prepared_sample_path,
            prepared_inputs=prepared_inputs,
            execution_context=execution_context,
        )
        wall_time_seconds = round(time.perf_counter() - child_started, 3)
        artifacts.extend(_collect_run_artifacts(result))
        metrics = result.metadata.get("metrics", {})
        entry = {
            "horizon": int(horizon),
            "status": result.metadata.get("status", "blocked"),
            "run_dir": _extract_run_path(result),
            "effective_mask_ratio": metrics.get("mask_ratio"),
            "mean_residual_norm": metrics.get("mean_residual_norm"),
            "uncertainty_mean": metrics.get("uncertainty_mean"),
            "wall_time_seconds": wall_time_seconds,
            "overrides": overrides,
        }
        if entry["status"] != "ok":
            entry["error"] = result.metadata.get("error")
        run_entries.append(entry)

    total_wall_time_seconds = round(time.perf_counter() - sweep_started, 3)
    timing = _timing_summary(run_entries) | {"total_wall_time_seconds": total_wall_time_seconds}
    metadata = {
        "status": "ok" if all(entry["status"] == "ok" for entry in run_entries) else "partial",
        "message": "Temporal sweep executed through child extract runs.",
        "reuse_status": reuse_status,
        "timing": timing,
        "reuse_benefit": _reuse_benefit_summary(reuse_status, len(run_entries)),
        "runs": run_entries,
    }
    benchmark_requested = bool(getattr(args, "benchmark_no_reuse", False))
    benchmark_enabled = benchmark_requested and not bool(getattr(args, "no_reuse", False)) and (
        reuse_status.get("adapter_reused") or reuse_status.get("sample_reused")
    )
    if benchmark_enabled:
        benchmark_entries: list[dict[str, Any]] = []
        benchmark_started = time.perf_counter()
        benchmark_child_root = run_dir / "benchmark_runs"
        for horizon in args.horizons:
            overrides = _temporal_overrides(args.model, int(horizon), base_config)
            child_started = time.perf_counter()
            result = execute_extract(
                model_name=args.model,
                checkpoint_source=resolved_checkpoint,
                data_path=args.video,
                analysis=args.analysis,
                output_dir=benchmark_child_root,
                model_config_path=config_path,
                config_overrides=overrides,
                run_stem=f"{args.model}_{args.analysis}_horizon_{int(horizon)}_benchmark_noreuse",
                execution_context={
                    "reused_adapter": False,
                    "reused_sample": False,
                    "reuse_mode": "benchmark_no_reuse",
                    "sweep_parent_run": str(run_dir),
                },
            )
            wall_time_seconds = round(time.perf_counter() - child_started, 3)
            artifacts.extend(_collect_run_artifacts(result))
            metrics = result.metadata.get("metrics", {})
            entry = {
                "horizon": int(horizon),
                "status": result.metadata.get("status", "blocked"),
                "run_dir": _extract_run_path(result),
                "effective_mask_ratio": metrics.get("mask_ratio"),
                "mean_residual_norm": metrics.get("mean_residual_norm"),
                "uncertainty_mean": metrics.get("uncertainty_mean"),
                "wall_time_seconds": wall_time_seconds,
                "overrides": overrides,
            }
            if entry["status"] != "ok":
                entry["error"] = result.metadata.get("error")
            benchmark_entries.append(entry)
        benchmark_timing = _timing_summary(benchmark_entries) | {
            "total_wall_time_seconds": round(time.perf_counter() - benchmark_started, 3)
        }
        metadata["benchmark"] = {
            "status": "ok" if all(entry["status"] == "ok" for entry in benchmark_entries) else "partial",
            "message": "Executed additional no-reuse timing baseline.",
        } | _benchmark_timing_summary(timing, benchmark_timing)
        metadata["benchmark_runs"] = benchmark_entries
    elif benchmark_requested:
        reason = "primary run already uses per-child loading" if bool(getattr(args, "no_reuse", False)) else "reused preload path was unavailable"
        metadata["benchmark"] = {
            "status": "skipped",
            "reason": reason,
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
