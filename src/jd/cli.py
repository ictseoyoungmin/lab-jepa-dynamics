from __future__ import annotations

import argparse
import json
from pathlib import Path

from jd.runners.compare import run_compare
from jd.runners.extract import run_extract
from jd.runners.report import run_report
from jd.runners.sweeps import run_mask_sweep, run_temporal_sweep


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jd",
        description=(
            "JEPA-Dynamics: unified analysis toolkit for representation, prediction, and "
            "temporal dynamics in self-supervised visual models."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Dump activations and metadata")
    extract.add_argument(
        "--model",
        required=True,
        choices=["dino", "ijepa", "vjepa", "vjepa2", "vjepa2official", "vjepa21"],
    )
    extract.add_argument("--ckpt", type=str)
    extract.add_argument("--data", required=True, type=Path)
    extract.add_argument("--analysis", default="repr", choices=["repr", "predictor", "training"])
    extract.add_argument("--model-config", type=Path)
    extract.add_argument(
        "--set",
        dest="config_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override model config values, e.g. --set temporal_mask_frames=2",
    )
    extract.add_argument("--output-dir", default=Path("outputs"), type=Path)

    compare = subparsers.add_parser("compare", help="Compare outputs across models")
    compare.add_argument(
        "--model-a",
        required=True,
        choices=["dino", "ijepa", "vjepa", "vjepa2", "vjepa2official", "vjepa21"],
    )
    compare.add_argument(
        "--model-b",
        required=True,
        choices=["dino", "ijepa", "vjepa", "vjepa2", "vjepa2official", "vjepa21"],
    )
    compare.add_argument("--suite", required=True, choices=["repr", "predictor", "training"])
    compare.add_argument("--run-a", type=Path)
    compare.add_argument("--run-b", type=Path)
    compare.add_argument("--output-dir", default=Path("outputs"), type=Path)

    sweep = subparsers.add_parser("sweep-mask", help="Execute mask ratio experiments")
    sweep.add_argument("--model", required=True, choices=["ijepa", "vjepa", "vjepa2"])
    sweep.add_argument("--ckpt", type=str)
    sweep.add_argument("--data", required=True, type=Path)
    sweep.add_argument("--analysis", default="predictor", choices=["predictor"])
    sweep.add_argument("--model-config", type=Path)
    sweep.add_argument("--ratios", nargs="+", required=True, type=float)
    sweep.add_argument(
        "--no-reuse",
        action="store_true",
        help="Disable adapter/sample reuse across child runs",
    )
    sweep.add_argument(
        "--benchmark-no-reuse",
        action="store_true",
        help="After a reused sweep, run an additional no-reuse timing baseline",
    )
    sweep.add_argument("--output-dir", default=Path("outputs"), type=Path)

    temporal = subparsers.add_parser("temporal", help="Execute temporal horizon experiments")
    temporal.add_argument("--model", required=True, choices=["vjepa", "vjepa2"])
    temporal.add_argument("--ckpt", type=str)
    temporal.add_argument("--video", required=True, type=Path)
    temporal.add_argument("--analysis", default="predictor", choices=["predictor"])
    temporal.add_argument("--model-config", type=Path)
    temporal.add_argument("--horizons", nargs="+", required=True, type=int)
    temporal.add_argument(
        "--no-reuse",
        action="store_true",
        help="Disable adapter/sample reuse across child runs",
    )
    temporal.add_argument(
        "--benchmark-no-reuse",
        action="store_true",
        help="After a reused sweep, run an additional no-reuse timing baseline",
    )
    temporal.add_argument("--output-dir", default=Path("outputs"), type=Path)

    report = subparsers.add_parser("report", help="Render an HTML report from a run")
    report.add_argument("--run", required=True, type=Path)
    report.add_argument("--output-dir", default=Path("outputs"), type=Path)

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "extract":
        result = run_extract(args)
    elif args.command == "compare":
        result = run_compare(args)
    elif args.command == "sweep-mask":
        result = run_mask_sweep(args)
    elif args.command == "temporal":
        result = run_temporal_sweep(args)
    elif args.command == "report":
        result = run_report(args)
    else:
        parser.error(f"unsupported command: {args.command}")
        return 2

    print(json.dumps({"summary": result.summary, "metadata": result.metadata}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
