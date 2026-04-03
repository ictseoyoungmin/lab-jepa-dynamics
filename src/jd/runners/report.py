from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from jd.types import RunnerResult
from jd.viz.reports import render_run_report


def run_report(args: Namespace) -> RunnerResult:
    run_path = Path(args.run)
    report_path = render_run_report(run_path)
    metadata = {"run": str(args.run), "output_dir": str(args.output_dir), "report": str(report_path)}
    return RunnerResult(
        command="report",
        summary=f"Rendered HTML report at {report_path}",
        metadata=metadata,
    )
