from __future__ import annotations

import json
import os
from html import escape
from pathlib import Path

from jd.utils.io import read_json, write_text
from jd.viz.overlays import ensure_run_overlays, relative_overlay_path
from jd.viz.publication import ensure_publication_figure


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


def _metadata_rows(payload: dict, *, exclude: set[str]) -> list[tuple[str, str]]:
    return [
        (key, str(value))
        for key, value in payload.items()
        if key not in exclude
    ]


def _analysis_support_rows(payload: dict) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for analysis_name, support in payload.items():
        if not isinstance(support, dict):
            rows.append((str(analysis_name), str(support)))
            continue
        supported = "supported" if bool(support.get("supported")) else "blocked"
        reason = support.get("reason")
        if reason:
            supported = f"{supported} | {reason}"
        rows.append((str(analysis_name), supported))
    return rows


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
            f"<td>{escape(str(run.get('wall_time_seconds', 'n/a')))}</td>"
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


def _select_sweep_preview_artifact(overlay_manifest: dict) -> dict | None:
    artifacts = overlay_manifest.get("artifacts", [])
    if not artifacts:
        return None
    preferred_names = (
        "uncertainty_overlay",
        "attention_rollout_overlay",
        "attention_overlay",
        "mask_overlay",
        "input_preview",
    )
    by_name = {str(artifact.get("name")): artifact for artifact in artifacts if artifact.get("path")}
    for name in preferred_names:
        artifact = by_name.get(name)
        if artifact is not None:
            return artifact
    for artifact in artifacts:
        if artifact.get("path"):
            return artifact
    return None


def _sweep_preview_card(run_dir: Path, run: dict) -> str:
    child_run_dir = run.get("run_dir")
    if not child_run_dir:
        return ""
    child_run_path = Path(str(child_run_dir))
    child_report = child_run_path / "report.html"
    if not child_report.exists():
        return ""

    overlay_manifest = {}
    overlay_manifest_path = child_run_path / "overlays" / "manifest.json"
    try:
        if not overlay_manifest_path.exists():
            generated = ensure_run_overlays(child_run_path)
            if generated is not None and generated.exists():
                overlay_manifest_path = generated
        if overlay_manifest_path.exists():
            overlay_manifest = read_json(overlay_manifest_path)
    except Exception:
        overlay_manifest = {}

    artifact = _select_sweep_preview_artifact(overlay_manifest)
    parameter = run.get("ratio", run.get("horizon", "n/a"))
    label = "ratio" if "ratio" in run else "horizon" if "horizon" in run else "parameter"
    report_href = Path(os.path.relpath(child_report, run_dir)).as_posix()
    image_html = "<div class=\"preview-empty\">Preview unavailable</div>"
    caption = "No preview"
    if artifact is not None:
        image_href = escape(relative_overlay_path(run_dir, artifact["path"]))
        image_title = escape(str(artifact.get("title", artifact.get("name", "Preview"))))
        image_html = f'<img src="{image_href}" alt="{image_title}">'
        caption = image_title
    return (
        "<a class=\"preview-card\" href=\""
        + escape(report_href)
        + "\">"
        + image_html
        + "<div class=\"preview-body\">"
        + f"<strong>{escape(label)} {escape(str(parameter))}</strong>"
        + f"<span>{escape(str(run.get('status', 'unknown')))} | residual {escape(str(run.get('mean_residual_norm', 'n/a')))}</span>"
        + f"<span>wall {escape(str(run.get('wall_time_seconds', 'n/a')))}s | {caption}</span>"
        + "</div></a>"
    )


def _render_sweep_preview_cards(run_dir: Path, runs: list[dict]) -> str:
    cards = []
    for run in runs:
        card = _sweep_preview_card(run_dir, run)
        if card:
            cards.append(card)
    return "\n".join(cards)


def render_run_report(run_dir: Path) -> Path:
    manifest = read_json(run_dir / "manifest.json")
    metadata = read_json(run_dir / "metadata.json") if (run_dir / "metadata.json").exists() else {}
    metrics = read_json(run_dir / "metrics.json") if (run_dir / "metrics.json").exists() else {}
    overlay_manifest = {}
    overlay_error = None
    publication_figure = None
    try:
        overlay_manifest_path = ensure_run_overlays(run_dir)
        if overlay_manifest_path is not None and overlay_manifest_path.exists():
            overlay_manifest = read_json(overlay_manifest_path)
        publication_figure = ensure_publication_figure(run_dir, overlay_manifest=overlay_manifest)
    except Exception as exc:
        overlay_error = str(exc)

    file_rows = [(path.name, f"{path.stat().st_size} bytes") for path in sorted(run_dir.iterdir())]
    capability_rows = [
        (key, str(value))
        for key, value in manifest.get("capabilities", {}).items()
    ]
    analysis_support_rows = _analysis_support_rows(manifest.get("analysis_support", {}))
    status_rows = _metadata_rows(
        metadata,
        exclude={
            "analysis_support",
            "tensor_shapes",
            "runs",
            "benchmark",
            "benchmark_runs",
            "reuse_status",
            "execution_context",
            "checkpoint_info",
            "adapter_config",
            "timing",
            "reuse_benefit",
        },
    )
    shape_rows = [
        (key, str(value))
        for key, value in metadata.get("tensor_shapes", {}).items()
    ]
    metric_rows = [(key, str(value)) for key, value in metrics.items()]
    sweep_runs = metadata.get("runs", [])
    reuse_rows = _metadata_rows(metadata.get("reuse_status", {}), exclude=set())
    timing_rows = _metadata_rows(metadata.get("timing", {}), exclude=set())
    reuse_benefit_rows = _metadata_rows(metadata.get("reuse_benefit", {}), exclude=set())
    benchmark_rows = _metadata_rows(metadata.get("benchmark", {}), exclude=set())
    benchmark_runs = metadata.get("benchmark_runs", [])
    execution_context_rows = _metadata_rows(metadata.get("execution_context", {}), exclude=set())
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
    .preview-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 18px; margin-bottom: 24px; }}
    .preview-card {{ display: block; border: 1px solid #d7dee2; background: #fbfcfd; color: inherit; text-decoration: none; }}
    .preview-card img {{ width: 100%; height: auto; display: block; border-bottom: 1px solid #e2e8ec; }}
    .preview-body {{ padding: 12px; display: grid; gap: 6px; }}
    .preview-body span {{ font-size: 14px; color: #42515d; }}
    .preview-empty {{ min-height: 120px; display: grid; place-items: center; color: #60717e; background: #f6f8fa; border-bottom: 1px solid #e2e8ec; }}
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
      <table>{_render_rows([(key, str(value)) for key, value in manifest.items() if key not in {"capabilities", "analysis_support", "observation_units"}])}</table>
    </section>
    <section class="card">
      <h2>Capabilities</h2>
      <table>{_render_rows(capability_rows)}</table>
    </section>
  </div>
  {(
      "<section>"
      "<h2>Analysis Support</h2>"
      f"<table>{_render_rows(analysis_support_rows)}</table>"
      "</section>"
  ) if analysis_support_rows else ""}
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
      "<h2>Run Status</h2>"
      f"<table>{_render_rows(status_rows)}</table>"
      "</section>"
  ) if status_rows else ""}
  {(
      "<section>"
      "<h2>Sweep Reuse</h2>"
      f"<table>{_render_rows(reuse_rows)}</table>"
      "</section>"
  ) if reuse_rows else ""}
  {(
      "<section>"
      "<h2>Sweep Timing</h2>"
      f"<table>{_render_rows(timing_rows)}</table>"
      "</section>"
  ) if timing_rows else ""}
  {(
      "<section>"
      "<h2>Reuse Benefit</h2>"
      f"<table>{_render_rows(reuse_benefit_rows)}</table>"
      "</section>"
  ) if reuse_benefit_rows else ""}
  {(
      "<section>"
      "<h2>No-Reuse Benchmark</h2>"
      f"<table>{_render_rows(benchmark_rows)}</table>"
      "</section>"
  ) if benchmark_rows else ""}
  {(
      "<section>"
      "<h2>Execution Context</h2>"
      f"<table>{_render_rows(execution_context_rows)}</table>"
      "</section>"
  ) if execution_context_rows else ""}
  {(
      "<section>"
      "<h2>Publication Figure</h2>"
      f"<figure class=\"overlay-card\"><img src=\"{escape(Path(os.path.relpath(publication_figure, run_dir)).as_posix())}\" alt=\"Publication Figure\"></figure>"
      "</section>"
  ) if publication_figure is not None else ""}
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
      "<tr><th>Parameter</th><th>Status</th><th>Mean Residual</th><th>Uncertainty Mean</th><th>Wall Time (s)</th><th>Run Dir</th></tr>"
      f"{_render_sweep_rows(sweep_runs)}"
      "</table>"
      "</section>"
  ) if sweep_runs else ""}
  {(
      "<section>"
      "<h2>Sweep Previews</h2>"
      f"<div class=\"preview-grid\">{_render_sweep_preview_cards(run_dir, sweep_runs)}</div>"
      "</section>"
  ) if sweep_runs else ""}
  {(
      "<section>"
      "<h2>Benchmark Runs</h2>"
      "<table>"
      "<tr><th>Parameter</th><th>Status</th><th>Mean Residual</th><th>Uncertainty Mean</th><th>Wall Time (s)</th><th>Run Dir</th></tr>"
      f"{_render_sweep_rows(benchmark_runs)}"
      "</table>"
      "</section>"
  ) if benchmark_runs else ""}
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
