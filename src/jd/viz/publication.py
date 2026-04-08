from __future__ import annotations

import math
import os
import textwrap
from pathlib import Path
from typing import Any

from jd.utils.deps import require_module
from jd.utils.io import ensure_dir, read_json, write_json


FIGURE_BG = (247, 248, 250)
PANEL_BG = (255, 255, 255)
TEXT = (24, 32, 48)
SUBTLE = (93, 108, 123)
BORDER = (214, 221, 228)
ACCENT = (16, 92, 120)
ACCENT_B = (63, 167, 150)
WARM = (209, 73, 54)
GOLD = (214, 166, 74)
GRID = (231, 236, 240)


def _image_module():
    return require_module("PIL.Image", "pip install pillow")


def _image_draw_module():
    return require_module("PIL.ImageDraw", "pip install pillow")


def _image_font_module():
    return require_module("PIL.ImageFont", "pip install pillow")


def _load_font(size: int, *, bold: bool = False):
    image_font = _image_font_module()
    font_candidates: list[str] = []
    if os.name == "nt":
        windows_font_dir = Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts"
        if bold:
            font_candidates.extend(
                [
                    str(windows_font_dir / "segoeuib.ttf"),
                    str(windows_font_dir / "arialbd.ttf"),
                ]
            )
        else:
            font_candidates.extend(
                [
                    str(windows_font_dir / "segoeui.ttf"),
                    str(windows_font_dir / "arial.ttf"),
                ]
            )
    for candidate in font_candidates:
        if Path(candidate).exists():
            try:
                return image_font.truetype(candidate, size=size)
            except OSError:
                continue
    return image_font.load_default()


def _resolve_image_path(run_dir: Path, image_path: str | Path) -> Path:
    candidate = Path(image_path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate
    run_relative = run_dir / candidate
    if run_relative.exists():
        return run_relative
    return run_relative


def _load_image(run_dir: Path, image_path: str | Path):
    image_module = _image_module()
    resolved = _resolve_image_path(run_dir, image_path)
    return image_module.open(resolved).convert("RGB")


def _draw_panel(draw, box: tuple[int, int, int, int], *, title: str, subtitle: str | None = None) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=18, fill=PANEL_BG, outline=BORDER, width=2)
    title_font = _load_font(28, bold=True)
    subtitle_font = _load_font(18)
    draw.text((x0 + 24, y0 + 18), title, font=title_font, fill=TEXT)
    if subtitle:
        draw.text((x0 + 24, y0 + 56), subtitle, font=subtitle_font, fill=SUBTLE)


def _fit_image(image, size: tuple[int, int], *, background=PANEL_BG):
    image_module = _image_module()
    width, height = size
    target = image_module.new("RGB", size, color=background)
    if image.width == 0 or image.height == 0:
        return target
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        resample=image_module.Resampling.LANCZOS,
    )
    left = (width - resized.width) // 2
    top = (height - resized.height) // 2
    target.paste(resized, (left, top))
    return target


def _paste_panel_image(canvas, image, box: tuple[int, int, int, int], *, top_padding: int = 88) -> None:
    x0, y0, x1, y1 = box
    fitted = _fit_image(image, (x1 - x0 - 32, y1 - y0 - top_padding - 20))
    canvas.paste(fitted, (x0 + 16, y0 + top_padding))


def _draw_wrapped_text(draw, text: str, *, origin: tuple[int, int], width_chars: int, font, fill=TEXT, line_spacing: int = 6):
    x, y = origin
    for line in textwrap.wrap(text, width=max(20, width_chars)):
        draw.text((x, y), line, font=font, fill=fill)
        bbox = draw.textbbox((x, y), line, font=font)
        y += (bbox[3] - bbox[1]) + line_spacing
    return y


def _draw_metric_cards(draw, box: tuple[int, int, int, int], metrics: list[tuple[str, Any]]) -> None:
    x0, y0, x1, y1 = box
    title_font = _load_font(22, bold=True)
    key_font = _load_font(18, bold=True)
    value_font = _load_font(18)
    draw.text((x0, y0), "Key Metrics", font=title_font, fill=TEXT)
    card_y = y0 + 40
    card_height = 82
    card_gap = 14
    for index, (key, value) in enumerate(metrics):
        top = card_y + index * (card_height + card_gap)
        if top + card_height > y1:
            break
        draw.rounded_rectangle((x0, top, x1, top + card_height), radius=14, fill=(250, 251, 252), outline=BORDER, width=1)
        draw.text((x0 + 16, top + 14), key, font=key_font, fill=SUBTLE)
        draw.text((x0 + 16, top + 44), str(value), font=value_font, fill=TEXT)


def _draw_line_chart(
    draw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    y_label: str,
) -> None:
    x0, y0, x1, y1 = box
    _draw_panel(draw, box, title=title, subtitle=y_label)
    plot_x0 = x0 + 60
    plot_y0 = y0 + 92
    plot_x1 = x1 - 28
    plot_y1 = y1 - 48
    width = max(1, plot_x1 - plot_x0)
    height = max(1, plot_y1 - plot_y0)
    values = [value for _, points, _ in series for value in points]
    if not values:
        return
    value_min = min(values)
    value_max = max(values)
    if abs(value_max - value_min) < 1e-8:
        value_min -= 1.0
        value_max += 1.0
    for tick in range(5):
        ratio = tick / 4.0
        y = int(plot_y1 - ratio * height)
        draw.line((plot_x0, y, plot_x1, y), fill=GRID, width=1)
        tick_value = value_min + ratio * (value_max - value_min)
        draw.text((x0 + 12, y - 10), f"{tick_value:.2f}", font=_load_font(14), fill=SUBTLE)
    point_count = max(len(points) for _, points, _ in series)
    if point_count <= 0:
        return
    if point_count == 1:
        x_positions = [plot_x0 + width // 2]
    else:
        x_positions = [int(plot_x0 + index * width / (point_count - 1)) for index in range(point_count)]
    draw.line((plot_x0, plot_y0, plot_x0, plot_y1), fill=TEXT, width=2)
    draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=TEXT, width=2)
    for label, points, color in series:
        chart_points = []
        for index, value in enumerate(points):
            ratio = (value - value_min) / (value_max - value_min)
            y = int(plot_y1 - ratio * height)
            chart_points.append((x_positions[index], y))
        if len(chart_points) >= 2:
            draw.line(chart_points, fill=color, width=4)
        for px, py in chart_points:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
    legend_x = plot_x0
    legend_y = y0 + 48
    for label, _, color in series:
        draw.rounded_rectangle((legend_x, legend_y, legend_x + 14, legend_y + 14), radius=3, fill=color)
        draw.text((legend_x + 22, legend_y - 3), label, font=_load_font(16), fill=SUBTLE)
        legend_x += 160


def _draw_bar_chart(
    draw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    values: list[float],
    color: tuple[int, int, int] = ACCENT,
) -> None:
    x0, y0, x1, y1 = box
    _draw_panel(draw, box, title=title, subtitle="Normalized magnitude")
    plot_x0 = x0 + 48
    plot_y0 = y0 + 92
    plot_x1 = x1 - 24
    plot_y1 = y1 - 44
    width = max(1, plot_x1 - plot_x0)
    height = max(1, plot_y1 - plot_y0)
    if not values:
        return
    max_value = max(values)
    if max_value <= 1e-12:
        max_value = 1.0
    bar_count = len(values)
    bar_gap = 12
    bar_width = max(8, int((width - bar_gap * max(0, bar_count - 1)) / max(1, bar_count)))
    for index, value in enumerate(values):
        left = plot_x0 + index * (bar_width + bar_gap)
        bar_height = int((value / max_value) * height)
        top = plot_y1 - bar_height
        draw.rounded_rectangle((left, top, left + bar_width, plot_y1), radius=6, fill=color)
        draw.text((left, plot_y1 + 8), str(index + 1), font=_load_font(14), fill=SUBTLE)
    draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=TEXT, width=2)


def _draw_horizontal_delta_chart(
    draw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    rows: list[dict[str, Any]],
    limit: int = 8,
) -> None:
    x0, y0, x1, y1 = box
    _draw_panel(draw, box, title=title, subtitle="Top shared metric deltas")
    chart_rows = sorted(rows, key=lambda item: abs(float(item.get("delta_b_minus_a", 0.0))), reverse=True)[:limit]
    if not chart_rows:
        return
    plot_x0 = x0 + 180
    plot_x1 = x1 - 36
    top = y0 + 90
    row_height = max(28, int((y1 - top - 24) / max(1, len(chart_rows))))
    max_abs = max(abs(float(row.get("delta_b_minus_a", 0.0))) for row in chart_rows) or 1.0
    center = int((plot_x0 + plot_x1) / 2)
    draw.line((center, top - 8, center, y1 - 22), fill=GRID, width=2)
    for index, row in enumerate(chart_rows):
        y = top + index * row_height
        metric = str(row.get("metric", "metric"))
        delta = float(row.get("delta_b_minus_a", 0.0))
        ratio = abs(delta) / max_abs
        bar_extent = int((plot_x1 - plot_x0) * 0.45 * ratio)
        color = WARM if delta >= 0 else ACCENT
        if delta >= 0:
            bar_box = (center, y + 8, center + bar_extent, y + row_height - 8)
        else:
            bar_box = (center - bar_extent, y + 8, center, y + row_height - 8)
        draw.rounded_rectangle(bar_box, radius=6, fill=color)
        draw.text((x0 + 20, y + 6), metric, font=_load_font(16), fill=TEXT)
        anchor_x = center + bar_extent + 10 if delta >= 0 else center - bar_extent - 74
        draw.text((anchor_x, y + 6), f"{delta:+.3f}", font=_load_font(16), fill=SUBTLE)


def _overlay_lookup(overlay_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(artifact.get("name")): artifact
        for artifact in overlay_manifest.get("artifacts", [])
        if artifact.get("path")
    }


def _pick_overlay_artifact(overlay_manifest: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any] | None:
    by_name = _overlay_lookup(overlay_manifest)
    for name in names:
        artifact = by_name.get(name)
        if artifact is not None:
            return artifact
    artifacts = overlay_manifest.get("artifacts", [])
    for artifact in artifacts:
        if artifact.get("path"):
            return artifact
    return None


def _metric_value(metrics: dict[str, Any], key: str, default: str = "n/a") -> str:
    value = metrics.get(key)
    if value is None:
        return default
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def ensure_publication_figure(run_dir: Path, *, overlay_manifest: dict[str, Any] | None = None) -> Path | None:
    manifest = read_json(run_dir / "manifest.json")
    metadata = read_json(run_dir / "metadata.json") if (run_dir / "metadata.json").exists() else {}
    metrics = read_json(run_dir / "metrics.json") if (run_dir / "metrics.json").exists() else {}
    overlay_manifest = overlay_manifest or {}

    image_module = _image_module()
    image_draw = _image_draw_module()
    canvas = image_module.new("RGB", (1920, 1280), color=FIGURE_BG)
    draw = image_draw.Draw(canvas)

    title_font = _load_font(42, bold=True)
    subtitle_font = _load_font(22)
    draw.text((72, 44), "JEPA-Dynamics Summary Figure", font=title_font, fill=TEXT)
    draw.text(
        (72, 102),
        f"{manifest.get('model', 'model')} | {manifest.get('analysis', 'analysis')} | status={metadata.get('status', 'unknown')}",
        font=subtitle_font,
        fill=SUBTLE,
    )

    if metadata.get("status") != "ok":
        error_box = (72, 170, 1848, 620)
        _draw_panel(draw, error_box, title="Blocked Run", subtitle="The selected analysis path did not execute")
        _draw_wrapped_text(
            draw,
            str(metadata.get("error", "No error message recorded")),
            origin=(100, 280),
            width_chars=120,
            font=_load_font(24),
            fill=TEXT,
            line_spacing=10,
        )
        publication_dir = run_dir / "publication"
        ensure_dir(publication_dir)
        output_path = publication_dir / "summary_figure.png"
        canvas.save(output_path)
        write_json(
            publication_dir / "manifest.json",
            {"artifacts": [{"name": "summary_figure", "path": str(output_path.relative_to(run_dir)), "title": "Publication Summary Figure"}]},
        )
        return output_path

    top_boxes = [
        (72, 170, 648, 690),
        (672, 170, 1248, 690),
        (1272, 170, 1848, 690),
    ]
    analysis = str(manifest.get("analysis", "repr"))
    overlay_primary = _pick_overlay_artifact(
        overlay_manifest,
        ("input_preview", "attention_rollout_overlay", "uncertainty_overlay"),
    )
    overlay_secondary = _pick_overlay_artifact(
        overlay_manifest,
        ("attention_rollout_overlay", "attention_overlay", "uncertainty_overlay", "mask_overlay"),
    )
    if analysis == "predictor":
        overlay_primary = _pick_overlay_artifact(overlay_manifest, ("input_preview", "uncertainty_overlay"))
        overlay_secondary = _pick_overlay_artifact(overlay_manifest, ("uncertainty_overlay", "mask_overlay"))

    if overlay_primary is not None:
        _draw_panel(draw, top_boxes[0], title="Sample", subtitle=str(overlay_primary.get("title", "Input preview")))
        _paste_panel_image(canvas, _load_image(run_dir, overlay_primary["path"]), top_boxes[0])
    else:
        _draw_panel(draw, top_boxes[0], title="Sample", subtitle="Preview unavailable")
    if overlay_secondary is not None:
        _draw_panel(draw, top_boxes[1], title="Primary Overlay", subtitle=str(overlay_secondary.get("title", "Overlay")))
        _paste_panel_image(canvas, _load_image(run_dir, overlay_secondary["path"]), top_boxes[1])
    else:
        _draw_panel(draw, top_boxes[1], title="Primary Overlay", subtitle="Overlay unavailable")

    metric_cards = [
        ("Tokens", _metric_value(metrics, "token_count", _metric_value(metrics, "target_token_count"))),
        ("Eff. Rank", _metric_value(metrics, "effective_rank")),
        ("Anisotropy", _metric_value(metrics, "anisotropy")),
        ("Collapse", _metric_value(metrics, "collapse_score")),
        ("Residual Mean", _metric_value(metrics, "mean_residual_norm")),
        ("Uncertainty Mean", _metric_value(metrics, "uncertainty_mean")),
        ("CKA", _metric_value(metrics, "first_last_linear_cka")),
    ]
    _draw_panel(draw, top_boxes[2], title="Summary", subtitle="Figure-ready scalar view")
    _draw_metric_cards(draw, (top_boxes[2][0] + 24, top_boxes[2][1] + 90, top_boxes[2][2] - 24, top_boxes[2][3] - 24), metric_cards)

    if analysis == "repr":
        bottom_left = (72, 736, 936, 1220)
        bottom_right = (984, 736, 1848, 1220)
        drift = [float(value) for value in metrics.get("feature_norm_drift", [])]
        cosine = [float(value) for value in metrics.get("cosine_trajectory", [])]
        _draw_line_chart(
            draw,
            bottom_left,
            title="Layer Trajectory",
            series=[
                ("Norm Drift", drift, ACCENT),
                ("Cosine", cosine, ACCENT_B),
            ],
            y_label="Layer-to-layer progression",
        )
        _draw_bar_chart(
            draw,
            bottom_right,
            title="Top Singular Values",
            values=[float(value) for value in metrics.get("top_singular_values", [])[:8]],
            color=GOLD,
        )
    else:
        bottom_left = (72, 736, 936, 1220)
        bottom_right = (984, 736, 1848, 1220)
        _draw_bar_chart(
            draw,
            bottom_left,
            title="Residual Summary",
            values=[
                float(metrics.get("mean_residual_norm", 0.0) or 0.0),
                float(metrics.get("max_residual_norm", 0.0) or 0.0),
                float(metrics.get("uncertainty_mean", 0.0) or 0.0),
                float(metrics.get("uncertainty_max", 0.0) or 0.0),
            ],
            color=WARM,
        )
        overlay_detail = _pick_overlay_artifact(overlay_manifest, ("mask_overlay", "uncertainty_heatmap", "uncertainty_overlay"))
        if overlay_detail is not None:
            _draw_panel(draw, bottom_right, title="Predictive Evidence", subtitle=str(overlay_detail.get("title", "Overlay")))
            _paste_panel_image(canvas, _load_image(run_dir, overlay_detail["path"]), bottom_right)
        else:
            _draw_panel(draw, bottom_right, title="Predictive Evidence", subtitle="Overlay unavailable")

    publication_dir = run_dir / "publication"
    ensure_dir(publication_dir)
    output_path = publication_dir / "summary_figure.png"
    canvas.save(output_path)
    write_json(
        publication_dir / "manifest.json",
        {"artifacts": [{"name": "summary_figure", "path": str(output_path.relative_to(run_dir)), "title": "Publication Summary Figure"}]},
    )
    return output_path


def ensure_compare_publication_figure(
    run_dir: Path,
    *,
    manifest: dict[str, Any],
    metadata: dict[str, Any],
    tables_payload: dict[str, Any],
    overlay_manifest: dict[str, Any],
) -> Path | None:
    image_module = _image_module()
    image_draw = _image_draw_module()
    canvas = image_module.new("RGB", (1920, 1280), color=FIGURE_BG)
    draw = image_draw.Draw(canvas)

    title_font = _load_font(42, bold=True)
    subtitle_font = _load_font(22)
    draw.text((72, 44), "JEPA-Dynamics Compare Figure", font=title_font, fill=TEXT)
    draw.text(
        (72, 102),
        f"{manifest.get('model_a', 'A')} vs {manifest.get('model_b', 'B')} | suite={manifest.get('suite', 'suite')}",
        font=subtitle_font,
        fill=SUBTLE,
    )

    overlay_a = _pick_overlay_artifact(
        overlay_manifest,
        (
            "context_delta_overlay",
            "uncertainty_delta_overlay",
            "residual_delta_overlay",
            "layer_token_delta_layers_overlay",
        ),
    )
    overlay_b = _pick_overlay_artifact(
        overlay_manifest,
        (
            "layer_token_delta_layers_overlay",
            "attention_rollout_delta_layers_overlay",
            "unique_residual_b_overlay",
            "unique_residual_a_overlay",
        ),
    )
    left_box = (72, 170, 648, 690)
    center_box = (672, 170, 1248, 690)
    right_box = (1272, 170, 1848, 690)

    if overlay_a is not None:
        _draw_panel(draw, left_box, title="Primary Delta", subtitle=str(overlay_a.get("title", "Overlay")))
        _paste_panel_image(canvas, _load_image(run_dir, overlay_a["path"]), left_box)
    else:
        _draw_panel(draw, left_box, title="Primary Delta", subtitle="Overlay unavailable")
    if overlay_b is not None:
        _draw_panel(draw, center_box, title="Secondary Delta", subtitle=str(overlay_b.get("title", "Overlay")))
        _paste_panel_image(canvas, _load_image(run_dir, overlay_b["path"]), center_box)
    else:
        _draw_panel(draw, center_box, title="Secondary Delta", subtitle="Overlay unavailable")

    summary_cards = [
        ("Status", str(metadata.get("status", "unknown"))),
        ("Same Sample", str(metadata.get("same_sample_path", "n/a"))),
        ("Predictor Mode", str(metadata.get("predictor_compare_mode", "n/a"))),
        ("Warnings", str(len(metadata.get("warnings", [])))),
    ]
    _draw_panel(draw, right_box, title="Compare Summary", subtitle="High-level run state")
    _draw_metric_cards(draw, (right_box[0] + 24, right_box[1] + 90, right_box[2] - 24, right_box[3] - 24), summary_cards)

    metric_rows = tables_payload.get("shared_metric_rows", [])
    _draw_horizontal_delta_chart(
        draw,
        (72, 736, 936, 1220),
        title="Shared Metric Deltas",
        rows=metric_rows,
    )

    if tables_payload.get("predictor_temporal_band_rows"):
        chart_rows = tables_payload.get("predictor_temporal_band_rows", [])
    elif tables_payload.get("vjepa_temporal_band_rows"):
        chart_rows = tables_payload.get("vjepa_temporal_band_rows", [])
    else:
        chart_rows = []
    if chart_rows:
        band_values = [float(row.get("mean_abs_delta", 0.0) or 0.0) for row in chart_rows[:6]]
        _draw_bar_chart(
            draw,
            (984, 736, 1848, 1220),
            title="Temporal Band Magnitude",
            values=band_values,
            color=ACCENT_B,
        )
    else:
        compare_rows = tables_payload.get("predictor_compare_rows", [])
        overlap = []
        for row in compare_rows[:4]:
            for key in ("overlap_fraction", "mean_abs_residual_delta", "max_abs_residual_delta"):
                value = row.get(key)
                if isinstance(value, (int, float)):
                    overlap.append(float(value))
        _draw_bar_chart(
            draw,
            (984, 736, 1848, 1220),
            title="Compare Summary Bars",
            values=overlap or [0.0],
            color=GOLD,
        )

    publication_dir = run_dir / "publication"
    ensure_dir(publication_dir)
    output_path = publication_dir / "compare_figure.png"
    canvas.save(output_path)
    write_json(
        publication_dir / "manifest.json",
        {"artifacts": [{"name": "compare_figure", "path": str(output_path.relative_to(run_dir)), "title": "Publication Compare Figure"}]},
    )
    return output_path
