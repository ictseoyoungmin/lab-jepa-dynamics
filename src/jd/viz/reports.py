from __future__ import annotations

import json
import os
from html import escape
from pathlib import Path

from jd.utils.io import read_json, write_text
from jd.viz.overlays import ensure_run_overlays, relative_overlay_path


def _render_value(value) -> str:
    if isinstance(value, (dict, list)):
        return f"<pre>{escape(json.dumps(value, indent=2))}</pre>"
    return escape(str(value))


def _render_rows(items: list[tuple[str, str]]) -> str:
    rows = []
    for key, value in items:
        rows.append(
            "<tr>"
            f"<th>{escape(str(key))}</th>"
            f"<td>{_render_value(value)}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _render_sweep_rows(runs: list[dict]) -> str:
    rows = []
    for run in runs:
        parameter = run.get("ratio", run.get("horizon", "n/a"))
        report_cell = escape(str(run.get("run_dir", "n/a")))
        run_dir = run.get("run_dir")
        if run_dir:
            child_report = Path(run_dir) / "report.html"
            if child_report.exists():
                href = Path(os.path.relpath(child_report, Path(run_dir).parent.parent)).as_posix()
                report_cell = f'<a href="{escape(href)}">{escape(str(run_dir))}</a>'
        rows.append(
            "<tr>"
            f"<td>{escape(str(parameter))}</td>"
            f"<td>{escape(str(run.get('status', 'unknown')))}</td>"
            f"<td>{escape(str(run.get('mean_residual_norm', 'n/a')))}</td>"
            f"<td>{escape(str(run.get('uncertainty_mean', 'n/a')))}</td>"
            f"<td>{report_cell}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _render_overlay_cards(run_dir: Path, overlay_manifest: dict) -> str:
    artifacts = overlay_manifest.get("artifacts", [])
    if not artifacts:
        return ""
    cards = []
    for artifact in artifacts:
        path = artifact.get("path")
        if not path:
            continue
        href = escape(relative_overlay_path(run_dir, path))
        title = escape(str(artifact.get("title", artifact.get("name", "Overlay"))))
        mode = escape(str(artifact.get("mode", "overlay")))
        cards.append(
            "<figure class=\"overlay-card\">"
            f"<img src=\"{href}\" alt=\"{title}\">"
            f"<figcaption><strong>{title}</strong><br><span>{mode}</span></figcaption>"
            "</figure>"
        )
    return "\n".join(cards)


def _render_summary_tables(overlay_manifest: dict) -> str:
    summaries = overlay_manifest.get("summaries", [])
    if not summaries:
        return ""
    tables = []
    for summary in summaries:
        columns = summary.get("columns", [])
        rows = summary.get("rows", [])
        if not columns or not rows:
            continue
        header = "".join(f"<th>{escape(str(column))}</th>" for column in columns)
        body_rows = []
        for row in rows:
            body_rows.append(
                "<tr>"
                + "".join(f"<td>{escape(str(row.get(column, '')))}</td>" for column in columns)
                + "</tr>"
            )
        tables.append(
            "<section>"
            f"<h3>{escape(str(summary.get('title', summary.get('name', 'Summary'))))}</h3>"
            f"<table><tr>{header}</tr>{''.join(body_rows)}</table>"
            "</section>"
        )
    return "\n".join(tables)


def render_run_report(run_dir: Path) -> Path:
    manifest = read_json(run_dir / "manifest.json")
    metadata = read_json(run_dir / "metadata.json") if (run_dir / "metadata.json").exists() else {}
    metrics = read_json(run_dir / "metrics.json") if (run_dir / "metrics.json").exists() else {}
    overlay_manifest = {}
    overlay_error = None
    try:
        overlay_manifest_path = ensure_run_overlays(run_dir)
        if overlay_manifest_path is not None and overlay_manifest_path.exists():
            overlay_manifest = read_json(overlay_manifest_path)
    except Exception as exc:
        overlay_error = str(exc)

    file_rows = [(path.name, f"{path.stat().st_size} bytes") for path in sorted(run_dir.iterdir())]
    capability_rows = [
        (key, str(value))
        for key, value in manifest.get("capabilities", {}).items()
    ]
    shape_rows = [
        (key, str(value))
        for key, value in metadata.get("tensor_shapes", {}).items()
    ]
    metric_rows = [(key, str(value)) for key, value in metrics.items()]
    sweep_runs = metadata.get("runs", [])
    sweep_title = "Sweep Runs" if manifest.get("command") in {"sweep-mask", "temporal"} else None

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>JEPA-Dynamics Report</title>
  <style>
    body {{ font-family: Georgia, 'Times New Roman', serif; margin: 40px; color: #182028; }}
    h1, h2 {{ margin-bottom: 8px; }}
    p {{ max-width: 72ch; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #cfd8dc; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ width: 28%; background: #f6f8fa; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
    .card {{ border: 1px solid #d7dee2; padding: 16px; background: #fbfcfd; }}
    .overlay-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; }}
    .overlay-card {{ margin: 0; border: 1px solid #d7dee2; background: #fbfcfd; padding: 12px; }}
    .overlay-card img {{ width: 100%; height: auto; display: block; border: 1px solid #e2e8ec; }}
    .overlay-card figcaption {{ margin-top: 8px; font-size: 14px; }}
    code {{ background: #f0f3f5; padding: 1px 4px; }}
    a {{ color: #0f5c78; text-decoration: none; }}
  </style>
</head>
<body>
  <h1>JEPA-Dynamics Run Report</h1>
  <p>
    Model <code>{escape(str(manifest.get("model", "unknown")))}</code> with analysis
    <code>{escape(str(manifest.get("analysis", "unknown")))}</code>.
  </p>
  <div class="grid">
    <section class="card">
      <h2>Manifest</h2>
      <table>{_render_rows([(key, str(value)) for key, value in manifest.items() if key not in {"capabilities", "observation_units"}])}</table>
    </section>
    <section class="card">
      <h2>Capabilities</h2>
      <table>{_render_rows(capability_rows)}</table>
    </section>
  </div>
  <section>
    <h2>Tensor Shapes</h2>
    <table>{_render_rows(shape_rows)}</table>
  </section>
  <section>
    <h2>Metrics</h2>
    <table>{_render_rows(metric_rows)}</table>
  </section>
  {(
      "<section>"
      "<h2>Overlays</h2>"
      f"<div class=\"overlay-grid\">{_render_overlay_cards(run_dir, overlay_manifest)}</div>"
      "</section>"
  ) if overlay_manifest.get("artifacts") else ""}
  {(
      "<section>"
      "<h2>Overlay Summaries</h2>"
      f"{_render_summary_tables(overlay_manifest)}"
      "</section>"
  ) if overlay_manifest.get("summaries") else ""}
  {(
      "<section>"
      "<h2>Overlay Status</h2>"
      f"<p>{escape(overlay_error)}</p>"
      "</section>"
  ) if overlay_error else ""}
  {(
      "<section>"
      f"<h2>{escape(sweep_title)}</h2>"
      "<table>"
      "<tr><th>Parameter</th><th>Status</th><th>Mean Residual</th><th>Uncertainty Mean</th><th>Run Dir</th></tr>"
      f"{_render_sweep_rows(sweep_runs)}"
      "</table>"
      "</section>"
  ) if sweep_runs else ""}
  <section>
    <h2>Files</h2>
    <table>{_render_rows(file_rows)}</table>
  </section>
</body>
</html>
"""
    report_path = run_dir / "report.html"
    write_text(report_path, html)
    return report_path
