from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs"
DEFAULT_SAMPLES_ROOT = ROOT / "samples"
DEFAULT_ASSET_ROOT = ROOT / "artifacts" / "model_assets"
RUN_DIR_PATTERN = re.compile(r"\bat (?P<run_dir>.+)$")


CommandBuilder = Callable[[dict[str, Any], Path], list[str]]


@dataclass(frozen=True, slots=True)
class RegressionStep:
    name: str
    command_builder: CommandBuilder
    description: str
    expected_status: str = "ok"
    expected_error_substring: str | None = None
    requires: tuple[str, ...] = ()
    prerequisite_paths: tuple[Path, ...] = ()
    tags: tuple[str, ...] = field(default_factory=tuple)


def _python_command() -> list[str]:
    return [sys.executable, "-m", "jd.cli"]


def _append_output_dir(command: list[str], output_dir: Path) -> list[str]:
    return [*command, "--output-dir", str(output_dir)]


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path if not existing else os.pathsep.join([src_path, existing])
    return env


def _extract_run_dir(payload: dict[str, Any]) -> str | None:
    metadata = payload.get("metadata", {})
    run_dir = metadata.get("run_dir")
    if run_dir:
        return str(run_dir)
    summary = str(payload.get("summary", ""))
    match = RUN_DIR_PATTERN.search(summary)
    if match:
        return match.group("run_dir").strip()
    return None


def _load_json(stdout: str) -> dict[str, Any] | None:
    stdout = stdout.strip()
    if not stdout:
        return None
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return None


def _write_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_step(
    step: RegressionStep,
    *,
    context: dict[str, Any],
    run_output_root: Path,
    logs_root: Path,
    fail_fast: bool,
) -> dict[str, Any]:
    for dependency in step.requires:
        dependency_record = context["steps"].get(dependency)
        if dependency_record is None or dependency_record.get("status") != "passed":
            return {
                "name": step.name,
                "status": "skipped",
                "reason": f"dependency '{dependency}' did not pass",
                "description": step.description,
                "tags": list(step.tags),
            }

    missing_paths = [path for path in step.prerequisite_paths if not path.exists()]
    if missing_paths:
        return {
            "name": step.name,
            "status": "skipped",
            "reason": "missing prerequisites",
            "missing_paths": [str(path) for path in missing_paths],
            "description": step.description,
            "tags": list(step.tags),
        }

    command = step.command_builder(context, run_output_root)
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=ROOT,
        env=_build_env(),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - started, 3)
    stdout_path = logs_root / f"{step.name}.stdout.txt"
    stderr_path = logs_root / f"{step.name}.stderr.txt"
    _write_text(stdout_path, process.stdout)
    _write_text(stderr_path, process.stderr)

    payload = _load_json(process.stdout)
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    actual_status = metadata.get("status")
    error_message = metadata.get("error")
    run_dir = _extract_run_dir(payload or {})
    passed = process.returncode == 0 and actual_status == step.expected_status
    if step.expected_error_substring:
        passed = passed and isinstance(error_message, str) and step.expected_error_substring in error_message

    record = {
        "name": step.name,
        "status": "passed" if passed else "failed",
        "description": step.description,
        "command": command,
        "expected_status": step.expected_status,
        "actual_status": actual_status,
        "returncode": process.returncode,
        "elapsed_seconds": elapsed,
        "run_dir": run_dir,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "summary": payload.get("summary") if isinstance(payload, dict) else None,
        "error": error_message,
        "tags": list(step.tags),
    }
    if not passed:
        record["stdout_parse_error"] = None if payload is not None else "stdout was not valid JSON"
        if process.stderr.strip():
            record["stderr_tail"] = process.stderr.strip().splitlines()[-10:]
        if fail_fast:
            context["fail_fast_triggered"] = True

    if run_dir:
        context["run_dirs"][step.name] = run_dir
    return record


def _extract_command(
    *,
    model: str,
    data: Path,
    analysis: str,
    output_dir: Path,
    ckpt: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> list[str]:
    command = [*_python_command(), "extract", "--model", model, "--data", str(data), "--analysis", analysis]
    if ckpt:
        command.extend(["--ckpt", ckpt])
    for key, value in (overrides or {}).items():
        command.extend(["--set", f"{key}={json.dumps(value)}"])
    return _append_output_dir(command, output_dir)


def _compare_command(
    *,
    model_a: str,
    model_b: str,
    suite: str,
    run_a: str,
    run_b: str,
    output_dir: Path,
) -> list[str]:
    command = [
        *_python_command(),
        "compare",
        "--model-a",
        model_a,
        "--model-b",
        model_b,
        "--suite",
        suite,
        "--run-a",
        run_a,
        "--run-b",
        run_b,
    ]
    return _append_output_dir(command, output_dir)


def _quick_steps() -> list[RegressionStep]:
    return [
        RegressionStep(
            name="dino_repr_samples",
            description="Synthetic DINO repr extract on samples/images",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "synthetic_dino" / "synthetic_dino_teacher.ckpt",),
            tags=("quick", "extract", "image"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="dino",
                ckpt=str(DEFAULT_ASSET_ROOT / "synthetic_dino" / "synthetic_dino_teacher.ckpt"),
                data=DEFAULT_SAMPLES_ROOT / "images",
                analysis="repr",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="ijepa_predictor_samples",
            description="Synthetic I-JEPA predictor extract on samples/images",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "synthetic_ijepa" / "synthetic_ijepa.ckpt",),
            tags=("quick", "extract", "image", "predictor"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="ijepa",
                ckpt=str(DEFAULT_ASSET_ROOT / "synthetic_ijepa" / "synthetic_ijepa.ckpt"),
                data=DEFAULT_SAMPLES_ROOT / "images",
                analysis="predictor",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa_predictor_samples",
            description="Synthetic V-JEPA predictor extract on samples/videos",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "synthetic_vjepa" / "synthetic_vjepa.ckpt",),
            tags=("quick", "extract", "video", "predictor"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa",
                ckpt=str(DEFAULT_ASSET_ROOT / "synthetic_vjepa" / "synthetic_vjepa.ckpt"),
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="predictor",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa21_predictor_guard",
            description="Official V-JEPA 2.1 predictor path stays blocked with explicit distillation-space error",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "official_vjepa2" / "vjepa2_1_vitl_dist_vitG_384.pt",),
            expected_status="blocked",
            expected_error_substring="1664-dim distillation space",
            tags=("quick", "guard", "video", "predictor"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa21",
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="predictor",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa2_repr_samples",
            description="Hugging Face V-JEPA 2 repr extract on samples/videos",
            tags=("quick", "extract", "video", "repr"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa2",
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="repr",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa21_repr_samples",
            description="Official-repo V-JEPA 2.1 repr extract on samples/videos",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "official_vjepa2" / "vjepa2_1_vitl_dist_vitG_384.pt",),
            tags=("quick", "extract", "video", "repr"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa21",
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="repr",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa2_vs_vjepa21_repr_compare",
            description="Mixed-resolution V-JEPA 2 vs 2.1 repr compare on the same sample video",
            requires=("vjepa2_repr_samples", "vjepa21_repr_samples"),
            tags=("quick", "compare", "video", "repr"),
            command_builder=lambda ctx, output_dir: _compare_command(
                model_a="vjepa2",
                model_b="vjepa21",
                suite="repr",
                run_a=ctx["run_dirs"]["vjepa2_repr_samples"],
                run_b=ctx["run_dirs"]["vjepa21_repr_samples"],
                output_dir=output_dir,
            ),
        ),
    ]


def _compare_steps() -> list[RegressionStep]:
    return [
        RegressionStep(
            name="ijepa_predictor_224_samples",
            description="Synthetic I-JEPA predictor extract at 224px",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "synthetic_ijepa" / "synthetic_ijepa.ckpt",),
            tags=("compare", "extract", "image", "predictor"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="ijepa",
                ckpt=str(DEFAULT_ASSET_ROOT / "synthetic_ijepa" / "synthetic_ijepa.ckpt"),
                data=DEFAULT_SAMPLES_ROOT / "images",
                analysis="predictor",
                output_dir=output_dir,
                overrides={"image_size": 224},
            ),
        ),
        RegressionStep(
            name="ijepa_predictor_256_samples",
            description="Synthetic I-JEPA predictor extract at 256px",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "synthetic_ijepa" / "synthetic_ijepa_256.ckpt",),
            tags=("compare", "extract", "image", "predictor"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="ijepa",
                ckpt=str(DEFAULT_ASSET_ROOT / "synthetic_ijepa" / "synthetic_ijepa_256.ckpt"),
                data=DEFAULT_SAMPLES_ROOT / "images",
                analysis="predictor",
                output_dir=output_dir,
                overrides={"image_size": 256},
            ),
        ),
        RegressionStep(
            name="ijepa_mixed_predictor_compare",
            description="Mixed-resolution I-JEPA predictor compare on samples/images",
            requires=("ijepa_predictor_224_samples", "ijepa_predictor_256_samples"),
            tags=("compare", "image", "predictor"),
            command_builder=lambda ctx, output_dir: _compare_command(
                model_a="ijepa",
                model_b="ijepa",
                suite="predictor",
                run_a=ctx["run_dirs"]["ijepa_predictor_224_samples"],
                run_b=ctx["run_dirs"]["ijepa_predictor_256_samples"],
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa_predictor_224_samples",
            description="Synthetic V-JEPA predictor extract at 224px / 4f",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "synthetic_vjepa" / "synthetic_vjepa.ckpt",),
            tags=("compare", "extract", "video", "predictor"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa",
                ckpt=str(DEFAULT_ASSET_ROOT / "synthetic_vjepa" / "synthetic_vjepa.ckpt"),
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="predictor",
                output_dir=output_dir,
                overrides={"image_size": 224, "num_frames": 4},
            ),
        ),
        RegressionStep(
            name="vjepa_predictor_256_samples",
            description="Synthetic V-JEPA predictor extract at 256px / 8f",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "synthetic_vjepa" / "synthetic_vjepa_256_8.ckpt",),
            tags=("compare", "extract", "video", "predictor"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa",
                ckpt=str(DEFAULT_ASSET_ROOT / "synthetic_vjepa" / "synthetic_vjepa_256_8.ckpt"),
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="predictor",
                output_dir=output_dir,
                overrides={"image_size": 256, "num_frames": 8},
            ),
        ),
        RegressionStep(
            name="vjepa_mixed_predictor_compare",
            description="Mixed-resolution V-JEPA predictor compare on samples/videos",
            requires=("vjepa_predictor_224_samples", "vjepa_predictor_256_samples"),
            tags=("compare", "video", "predictor"),
            command_builder=lambda ctx, output_dir: _compare_command(
                model_a="vjepa",
                model_b="vjepa",
                suite="predictor",
                run_a=ctx["run_dirs"]["vjepa_predictor_224_samples"],
                run_b=ctx["run_dirs"]["vjepa_predictor_256_samples"],
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa2_repr_compare_samples",
            description="Hugging Face V-JEPA 2 repr extract on samples/videos for compare suite",
            tags=("compare", "extract", "video", "repr"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa2",
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="repr",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa21_repr_compare_samples",
            description="Official-repo V-JEPA 2.1 repr extract on samples/videos for compare suite",
            prerequisite_paths=(DEFAULT_ASSET_ROOT / "official_vjepa2" / "vjepa2_1_vitl_dist_vitG_384.pt",),
            tags=("compare", "extract", "video", "repr"),
            command_builder=lambda _ctx, output_dir: _extract_command(
                model="vjepa21",
                data=DEFAULT_SAMPLES_ROOT / "videos",
                analysis="repr",
                output_dir=output_dir,
            ),
        ),
        RegressionStep(
            name="vjepa2_vs_vjepa21_repr_compare_samples",
            description="Mixed-resolution V-JEPA 2 vs 2.1 repr compare on samples/videos",
            requires=("vjepa2_repr_compare_samples", "vjepa21_repr_compare_samples"),
            tags=("compare", "video", "repr"),
            command_builder=lambda ctx, output_dir: _compare_command(
                model_a="vjepa2",
                model_b="vjepa21",
                suite="repr",
                run_a=ctx["run_dirs"]["vjepa2_repr_compare_samples"],
                run_b=ctx["run_dirs"]["vjepa21_repr_compare_samples"],
                output_dir=output_dir,
            ),
        ),
    ]


def _dedupe_steps(steps: list[RegressionStep]) -> list[RegressionStep]:
    seen: set[str] = set()
    ordered: list[RegressionStep] = []
    for step in steps:
        if step.name in seen:
            continue
        seen.add(step.name)
        ordered.append(step)
    return ordered


def _suite_steps(name: str) -> list[RegressionStep]:
    if name == "quick":
        return _quick_steps()
    if name == "compare":
        return _compare_steps()
    if name == "full":
        return _dedupe_steps([*_quick_steps(), *_compare_steps()])
    raise ValueError(f"unknown suite: {name}")


def _markdown_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# Samples Regression",
        "",
        f"- suite: `{summary['suite']}`",
        f"- overall_status: `{summary['overall_status']}`",
        f"- passed: `{summary['passed']}`",
        f"- failed: `{summary['failed']}`",
        f"- skipped: `{summary['skipped']}`",
        f"- duration_seconds: `{summary['duration_seconds']}`",
        "",
        "## Steps",
        "",
    ]
    for step in summary["steps"]:
        line = f"- `{step['name']}`: `{step['status']}`"
        if step.get("run_dir"):
            line += f" | `{step['run_dir']}`"
        if step.get("reason"):
            line += f" | {step['reason']}"
        if step.get("error"):
            line += f" | {step['error']}"
        lines.append(line)
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run sample-based JEPA-Dynamics regression checks.")
    parser.add_argument("--suite", choices=["quick", "compare", "full"], default="quick")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    regression_root = args.output_root / f"samples_regression_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run_output_root = regression_root / "runs"
    logs_root = regression_root / "logs"
    regression_root.mkdir(parents=True, exist_ok=True)

    context: dict[str, Any] = {
        "steps": {},
        "run_dirs": {},
        "fail_fast_triggered": False,
    }
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for step in _suite_steps(args.suite):
        record = _run_step(
            step,
            context=context,
            run_output_root=run_output_root,
            logs_root=logs_root,
            fail_fast=bool(args.fail_fast),
        )
        results.append(record)
        context["steps"][step.name] = record
        if context["fail_fast_triggered"]:
            break

    duration_seconds = round(time.perf_counter() - started, 3)
    passed = sum(1 for record in results if record["status"] == "passed")
    failed = sum(1 for record in results if record["status"] == "failed")
    skipped = sum(1 for record in results if record["status"] == "skipped")
    summary = {
        "suite": args.suite,
        "overall_status": "failed" if failed else "passed",
        "duration_seconds": duration_seconds,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "steps": results,
        "regression_root": str(regression_root),
        "run_output_root": str(run_output_root),
        "logs_root": str(logs_root),
    }
    _write_json(regression_root / "summary.json", summary)
    _write_text(regression_root / "summary.md", _markdown_summary(summary))
    print(json.dumps(summary, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
