from __future__ import annotations

import math
import os
from argparse import Namespace
from dataclasses import asdict, dataclass
from html import escape
from numbers import Real
from pathlib import Path
from typing import Any

from jd.data.loaders import load_sample_tensor
from jd.types import RunArtifact, RunnerResult
from jd.utils.deps import require_module, require_torch
from jd.utils.io import ensure_dir, make_run_dir, read_json, write_json, write_text
from jd.viz.overlays import (
    OverlayArtifact,
    OverlaySummary,
    _align_temporal_maps,
    _blend_overlay,
    _extract_attention_rollout_layer_maps,
    _extract_attention_rollout_map,
    _extract_cls_attention_layer_maps,
    _extract_cls_attention_map,
    _make_contact_sheet,
    _make_labeled_contact_sheet,
    _mask_map_to_rgb,
    _normalize_score_map,
    _normalize_signed_score_map,
    _render_mask_overlay,
    _render_scalar_overlay_pair,
    _resize_score_map,
    _render_signed_overlay_pair,
    _save_image,
    _score_map_to_rgb,
    _signed_score_map_to_rgb,
    _tensor_to_rgb_array,
    relative_overlay_path,
)
from jd.viz.publication import ensure_compare_publication_figure


TABLE_LIMIT = 20
SUMMARY_TOP_K = 8


@dataclass(slots=True)
class RunBundle:
    run_dir: Path
    manifest: dict[str, Any]
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    tensors: dict[str, Any] | None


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


def _load_run_bundle(run_dir: Path) -> RunBundle:
    manifest = read_json(run_dir / "manifest.json")
    metadata = read_json(run_dir / "metadata.json") if (run_dir / "metadata.json").exists() else {}
    metrics = read_json(run_dir / "metrics.json") if (run_dir / "metrics.json").exists() else {}
    tensors = None
    tensors_path = run_dir / "tensors.pt"
    if tensors_path.exists():
        torch = require_torch()
        payload = torch.load(tensors_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            tensors = payload
    return RunBundle(run_dir=run_dir, manifest=manifest, metadata=metadata, metrics=metrics, tensors=tensors)


def _normalized_sample_path(bundle: RunBundle) -> str | None:
    sample_path = bundle.metadata.get("sample_path")
    if not sample_path:
        return None
    return Path(str(sample_path)).as_posix()


def _is_numeric(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _shared_metric_rows(bundle_a: RunBundle, bundle_b: RunBundle) -> list[dict[str, Any]]:
    return _metric_delta_rows(bundle_a.metrics, bundle_b.metrics)


def _metric_delta_rows(metrics_a: dict[str, Any], metrics_b: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    shared_keys = sorted(set(metrics_a) & set(metrics_b))
    for key in shared_keys:
        value_a = metrics_a[key]
        value_b = metrics_b[key]
        if not (_is_numeric(value_a) and _is_numeric(value_b)):
            continue
        delta = float(value_b) - float(value_a)
        relative = None
        if abs(float(value_a)) > 1e-12:
            relative = delta / float(value_a)
        rows.append(
            {
                "metric": key,
                "value_a": float(value_a),
                "value_b": float(value_b),
                "delta_b_minus_a": delta,
                "relative_b_minus_a": relative,
            }
        )
    rows.sort(key=lambda item: item["metric"])
    return rows


def _is_vjepa2_family_model(model_name: Any) -> bool:
    return str(model_name) in {"vjepa2", "vjepa21", "vjepa2official"}


def _video_layout_stats(bundle: RunBundle) -> dict[str, Any] | None:
    sample_shape = bundle.metadata.get("sample_shape", [])
    adapter_config = bundle.metadata.get("adapter_config", {})
    if len(sample_shape) < 5:
        return None

    frames = int(sample_shape[1])
    height = int(sample_shape[3])
    width = int(sample_shape[4])
    patch_size = int(adapter_config.get("patch_size", 16))
    tubelet_size = int(adapter_config.get("tubelet_size", 1))
    image_size = int(adapter_config.get("image_size", height))
    time_tokens = max(1, frames // max(1, tubelet_size))
    grid_height = max(1, height // max(1, patch_size))
    grid_width = max(1, width // max(1, patch_size))
    total_tokens = time_tokens * grid_height * grid_width
    visible_tokens = None
    if _is_numeric(bundle.metrics.get("token_count")):
        visible_tokens = int(bundle.metrics["token_count"])
    elif bundle.tensors is not None and hasattr(bundle.tensors.get("context"), "shape"):
        visible_tokens = int(bundle.tensors["context"].shape[1])
    if visible_tokens is None or visible_tokens <= 0:
        return None

    effective_rank_value = bundle.metrics.get("effective_rank")
    anisotropy_value = bundle.metrics.get("anisotropy")
    cka_value = bundle.metrics.get("first_last_linear_cka")
    visible_fraction = float(visible_tokens) / float(total_tokens) if total_tokens > 0 else None
    stats = {
        "image_size": image_size,
        "frame_count": frames,
        "patch_size": patch_size,
        "tubelet_size": tubelet_size,
        "grid_height": grid_height,
        "grid_width": grid_width,
        "time_tokens": time_tokens,
        "total_tokens": total_tokens,
        "visible_tokens": visible_tokens,
        "visible_fraction": visible_fraction,
        "tokens_per_frame": float(visible_tokens) / float(frames) if frames > 0 else None,
        "tokens_per_tubelet": float(visible_tokens) / float(time_tokens) if time_tokens > 0 else None,
        "effective_rank": float(effective_rank_value) if _is_numeric(effective_rank_value) else None,
        "anisotropy": float(anisotropy_value) if _is_numeric(anisotropy_value) else None,
        "first_last_linear_cka": float(cka_value) if _is_numeric(cka_value) else None,
    }
    if stats["effective_rank"] is not None:
        stats["effective_rank_per_1k_tokens"] = stats["effective_rank"] / float(visible_tokens) * 1000.0
    else:
        stats["effective_rank_per_1k_tokens"] = None
    return stats


def _layout_stats_rows(bundle_a: RunBundle, bundle_b: RunBundle) -> list[dict[str, Any]]:
    rows = []
    for label, bundle in (("A", bundle_a), ("B", bundle_b)):
        stats = _video_layout_stats(bundle)
        if stats is None:
            continue
        rows.append(
            {
                "run": label,
                "model": str(bundle.manifest.get("model")),
                "image_size": stats["image_size"],
                "frame_count": stats["frame_count"],
                "patch_grid": f'{stats["grid_height"]}x{stats["grid_width"]}',
                "time_tokens": stats["time_tokens"],
                "total_tokens": stats["total_tokens"],
                "visible_tokens": stats["visible_tokens"],
                "visible_fraction": stats["visible_fraction"],
                "tokens_per_frame": stats["tokens_per_frame"],
                "effective_rank": stats["effective_rank"],
                "effective_rank_per_1k_tokens": stats["effective_rank_per_1k_tokens"],
                "anisotropy": stats["anisotropy"],
                "first_last_linear_cka": stats["first_last_linear_cka"],
            }
        )
    return rows


def _shared_layer_video_repr_rows(bundle_a: RunBundle, bundle_b: RunBundle) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    shared_deltas = _shared_layer_video_repr_deltas(bundle_a, bundle_b)
    rows: list[dict[str, Any]] = []
    resampled_count = 0
    for item in shared_deltas:
        progression_rows = _scalar_progression_rows_3d(item["delta_volume"].unsqueeze(0), labels=[item["layer"]])
        if not progression_rows:
            continue
        row = dict(progression_rows[0])
        row["compare_mode"] = item["compare_mode"]
        row["layer_a_index"] = item["layer_a_index"]
        row["layer_b_index"] = item["layer_b_index"]
        rows.append(row)
        if item["compare_mode"] == "resampled":
            resampled_count += 1
    summary = {
        "shared_layer_count": len(rows),
        "resampled_shared_layer_count": resampled_count,
    }
    return rows, summary


def _shared_layer_video_repr_deltas(bundle_a: RunBundle, bundle_b: RunBundle) -> list[dict[str, Any]]:
    layer_tokens_pair = _tensor_pair(bundle_a, bundle_b, "layer_tokens")
    if layer_tokens_pair is None or layer_tokens_pair[0].ndim < 4 or layer_tokens_pair[1].ndim < 4:
        return []

    render_config = _common_compare_render_config(bundle_a, bundle_b)
    frame_count = int(render_config.get("num_frames") or bundle_a.metadata.get("sample_shape", [0, 1])[1] or 1)
    layer_pairs = _shared_layer_pairs(
        bundle_a,
        bundle_b,
        count_a=int(layer_tokens_pair[0].shape[0]),
        count_b=int(layer_tokens_pair[1].shape[0]),
    )
    rows: list[dict[str, Any]] = []
    for layer_index_a, layer_index_b, layer_id in layer_pairs:
        delta_volume = _token_delta_volume_from_sequence(
            layer_tokens_pair[0][layer_index_a],
            layer_tokens_pair[1][layer_index_b],
            bundle_a,
        )
        compare_mode = "exact"
        if delta_volume is None:
            delta_volume = _resampled_token_delta_volume(
                layer_tokens_pair[0][layer_index_a],
                bundle_a,
                layer_tokens_pair[1][layer_index_b],
                bundle_b,
            )
            compare_mode = "resampled"
        if delta_volume is None:
            continue
        aligned_delta = _align_temporal_maps(delta_volume, frame_count)
        rows.append(
            {
                "layer": str(layer_id),
                "compare_mode": compare_mode,
                "layer_a_index": int(layer_index_a),
                "layer_b_index": int(layer_index_b),
                "delta_volume": aligned_delta,
            }
        )
    return rows


def _context_video_repr_delta(bundle_a: RunBundle, bundle_b: RunBundle) -> dict[str, Any] | None:
    render_config = _common_compare_render_config(bundle_a, bundle_b)
    frame_count = int(render_config.get("num_frames") or bundle_a.metadata.get("sample_shape", [0, 1])[1] or 1)
    context_pair = _tensor_pair(bundle_a, bundle_b, "context")
    if context_pair is None or context_pair[0].ndim < 3 or context_pair[1].ndim < 3:
        return None
    delta_volume = _token_delta_volume_from_sequence(context_pair[0], context_pair[1], bundle_a)
    compare_mode = "exact"
    if delta_volume is None:
        delta_volume = _resampled_token_delta_volume(context_pair[0], bundle_a, context_pair[1], bundle_b)
        compare_mode = "resampled"
    if delta_volume is None:
        return None
    return {
        "compare_mode": compare_mode,
        "delta_volume": _align_temporal_maps(delta_volume, frame_count),
    }


def _vjepa_repr_compare_tables(bundle_a: RunBundle, bundle_b: RunBundle) -> tuple[dict[str, Any], dict[str, Any]]:
    layout_rows = _layout_stats_rows(bundle_a, bundle_b)
    if not layout_rows:
        return {}, {}

    stats_a = _video_layout_stats(bundle_a) or {}
    stats_b = _video_layout_stats(bundle_b) or {}
    normalized_metrics_a = {
        "image_size": stats_a.get("image_size"),
        "visible_fraction": stats_a.get("visible_fraction"),
        "tokens_per_frame": stats_a.get("tokens_per_frame"),
        "effective_rank_per_1k_tokens": stats_a.get("effective_rank_per_1k_tokens"),
    }
    normalized_metrics_b = {
        "image_size": stats_b.get("image_size"),
        "visible_fraction": stats_b.get("visible_fraction"),
        "tokens_per_frame": stats_b.get("tokens_per_frame"),
        "effective_rank_per_1k_tokens": stats_b.get("effective_rank_per_1k_tokens"),
    }
    context_delta = _context_video_repr_delta(bundle_a, bundle_b)
    context_band_rows = []
    if context_delta is not None:
        context_band_rows = [
            {"compare_mode": context_delta["compare_mode"], **row}
            for row in _temporal_band_rows_3d(context_delta["delta_volume"])
        ]
    shared_layer_rows, layer_summary = _shared_layer_video_repr_rows(bundle_a, bundle_b)
    shared_layer_deltas = _shared_layer_video_repr_deltas(bundle_a, bundle_b)
    shared_layer_band_rows = []
    for item in shared_layer_deltas:
        for band_row in _temporal_band_rows_3d(item["delta_volume"]):
            shared_layer_band_rows.append(
                {
                    "layer": item["layer"],
                    "compare_mode": item["compare_mode"],
                    **band_row,
                }
            )
    tables = {
        "vjepa_layout_rows": layout_rows,
        "vjepa_normalized_metric_rows": _metric_delta_rows(normalized_metrics_a, normalized_metrics_b),
        "vjepa_temporal_band_rows": context_band_rows,
        "vjepa_shared_layer_rows": shared_layer_rows,
        "vjepa_shared_layer_band_rows": shared_layer_band_rows,
    }
    summary_metrics = {
        "vjepa_visible_fraction_a": stats_a.get("visible_fraction"),
        "vjepa_visible_fraction_b": stats_b.get("visible_fraction"),
        "vjepa_effective_rank_per_1k_tokens_a": stats_a.get("effective_rank_per_1k_tokens"),
        "vjepa_effective_rank_per_1k_tokens_b": stats_b.get("effective_rank_per_1k_tokens"),
        "vjepa_shared_layer_count": layer_summary.get("shared_layer_count", 0),
        "vjepa_resampled_shared_layer_count": layer_summary.get("resampled_shared_layer_count", 0),
    }
    return tables, summary_metrics


def _position_records_2d(bundle: RunBundle) -> dict[tuple[int, int], dict[str, Any]]:
    torch = require_torch()
    functional = require_module("torch.nn.functional", "pip install torch")
    if bundle.tensors is None:
        return {}
    residual = bundle.tensors.get("residual")
    prediction = bundle.tensors.get("prediction")
    target = bundle.tensors.get("target")
    mask_map = bundle.tensors.get("mask_map")
    if not all(isinstance(item, torch.Tensor) for item in (residual, prediction, target, mask_map)):
        return {}
    if residual.ndim < 3 or prediction.ndim < 3 or target.ndim < 3 or mask_map.ndim < 3:
        return {}

    residual_tokens = residual[0].detach().cpu().float()
    prediction_tokens = prediction[0].detach().cpu().float()
    target_tokens = target[0].detach().cpu().float()
    mask = mask_map[0].detach().cpu().bool()
    positions = torch.nonzero(mask, as_tuple=False)
    count = min(positions.shape[0], residual_tokens.shape[0], prediction_tokens.shape[0], target_tokens.shape[0])
    if count <= 0:
        return {}

    residual_norms = torch.linalg.vector_norm(residual_tokens[:count], dim=-1)
    prediction_norms = torch.linalg.vector_norm(prediction_tokens[:count], dim=-1)
    target_norms = torch.linalg.vector_norm(target_tokens[:count], dim=-1)
    cosine = functional.cosine_similarity(prediction_tokens[:count], target_tokens[:count], dim=-1)
    records: dict[tuple[int, int], dict[str, Any]] = {}
    for token_index in range(count):
        row, col = positions[token_index].tolist()
        records[(int(row), int(col))] = {
            "token": int(token_index),
            "row": int(row),
            "col": int(col),
            "residual_norm": float(residual_norms[token_index].item()),
            "cosine": float(cosine[token_index].item()),
            "pred_norm": float(prediction_norms[token_index].item()),
            "target_norm": float(target_norms[token_index].item()),
        }
    return records


def _position_records_3d(bundle: RunBundle) -> dict[tuple[int, int, int], dict[str, Any]]:
    torch = require_torch()
    functional = require_module("torch.nn.functional", "pip install torch")
    if bundle.tensors is None:
        return {}
    residual = bundle.tensors.get("residual")
    prediction = bundle.tensors.get("prediction")
    target = bundle.tensors.get("target")
    mask_map = bundle.tensors.get("mask_map")
    if not all(isinstance(item, torch.Tensor) for item in (residual, prediction, target, mask_map)):
        return {}
    if residual.ndim < 3 or prediction.ndim < 3 or target.ndim < 3 or mask_map.ndim < 4:
        return {}

    residual_tokens = residual[0].detach().cpu().float()
    prediction_tokens = prediction[0].detach().cpu().float()
    target_tokens = target[0].detach().cpu().float()
    mask = mask_map[0].detach().cpu().bool()
    positions = torch.nonzero(mask, as_tuple=False)
    count = min(positions.shape[0], residual_tokens.shape[0], prediction_tokens.shape[0], target_tokens.shape[0])
    if count <= 0:
        return {}

    residual_norms = torch.linalg.vector_norm(residual_tokens[:count], dim=-1)
    prediction_norms = torch.linalg.vector_norm(prediction_tokens[:count], dim=-1)
    target_norms = torch.linalg.vector_norm(target_tokens[:count], dim=-1)
    cosine = functional.cosine_similarity(prediction_tokens[:count], target_tokens[:count], dim=-1)
    sample_shape = bundle.metadata.get("sample_shape", [])
    total_frames = int(sample_shape[1]) if len(sample_shape) >= 2 else None
    tubelet_size = int(bundle.metadata.get("adapter_config", {}).get("tubelet_size", 1))
    records: dict[tuple[int, int, int], dict[str, Any]] = {}
    for token_index in range(count):
        time_index, row, col = positions[token_index].tolist()
        frame_start = int(time_index) * max(1, tubelet_size)
        frame_end = frame_start + max(1, tubelet_size) - 1
        if total_frames is not None:
            frame_end = min(frame_end, total_frames - 1)
        records[(int(time_index), int(row), int(col))] = {
            "token": int(token_index),
            "time_index": int(time_index),
            "frame_start": int(frame_start),
            "frame_end": int(frame_end),
            "row": int(row),
            "col": int(col),
            "residual_norm": float(residual_norms[token_index].item()),
            "cosine": float(cosine[token_index].item()),
            "pred_norm": float(prediction_norms[token_index].item()),
            "target_norm": float(target_norms[token_index].item()),
        }
    return records


def _predictor_position_records(bundle: RunBundle) -> tuple[str | None, dict[Any, dict[str, Any]]]:
    input_kind = bundle.metadata.get("sample_shape")
    if bundle.tensors is None:
        return None, {}
    mask_map = bundle.tensors.get("mask_map")
    if mask_map is None or not hasattr(mask_map, "ndim"):
        return None, {}
    if mask_map.ndim == 3:
        return "image", _position_records_2d(bundle)
    if mask_map.ndim == 4:
        return "video", _position_records_3d(bundle)
    return None, {}


def _compare_position_records(
    records_a: dict[Any, dict[str, Any]],
    records_b: dict[Any, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    shared_keys = set(records_a) & set(records_b)
    only_a = set(records_a) - set(records_b)
    only_b = set(records_b) - set(records_a)

    matched_rows: list[dict[str, Any]] = []
    for key in shared_keys:
        row_a = records_a[key]
        row_b = records_b[key]
        row = {
            key_name: row_a[key_name]
            for key_name in ("time_index", "frame_start", "frame_end", "row", "col")
            if key_name in row_a
        }
        row.update(
            {
                "token_a": row_a.get("token"),
                "token_b": row_b.get("token"),
                "residual_a": row_a["residual_norm"],
                "residual_b": row_b["residual_norm"],
                "residual_delta_b_minus_a": row_b["residual_norm"] - row_a["residual_norm"],
                "cosine_a": row_a["cosine"],
                "cosine_b": row_b["cosine"],
                "cosine_delta_b_minus_a": row_b["cosine"] - row_a["cosine"],
                "pred_norm_a": row_a["pred_norm"],
                "pred_norm_b": row_b["pred_norm"],
                "target_norm_a": row_a["target_norm"],
                "target_norm_b": row_b["target_norm"],
            }
        )
        matched_rows.append(row)
    matched_rows.sort(key=lambda item: abs(item["residual_delta_b_minus_a"]), reverse=True)

    def _unique_rows(source_rows: dict[Any, dict[str, Any]], keys: set[Any]) -> list[dict[str, Any]]:
        rows = [source_rows[key] for key in keys]
        rows.sort(key=lambda item: item["residual_norm"], reverse=True)
        return rows

    return (
        matched_rows[:TABLE_LIMIT],
        _unique_rows(records_a, only_a)[:TABLE_LIMIT],
        _unique_rows(records_b, only_b)[:TABLE_LIMIT],
    )


def _relative_link(base_dir: Path, target: Path) -> str:
    return Path(os.path.relpath(target, base_dir)).as_posix()


def _render_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows or not columns:
        return "<p>No rows.</p>"
    header = "".join(f"<th>{escape(column)}</th>" for column in columns)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(row.get(column, '')))}</td>" for column in columns)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><tr>{header}</tr>{''.join(body)}</table>"


def _render_overlay_cards(run_dir: Path, overlay_manifest: dict[str, Any]) -> str:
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


def _render_summary_tables(overlay_manifest: dict[str, Any]) -> str:
    summaries = overlay_manifest.get("summaries", [])
    if not summaries:
        return ""
    tables = []
    for summary in summaries:
        columns = summary.get("columns", [])
        rows = summary.get("rows", [])
        if not columns or not rows:
            continue
        tables.append(
            "<section>"
            f"<h3>{escape(str(summary.get('title', summary.get('name', 'Summary'))))}</h3>"
            f"{_render_table(rows, columns)}"
            "</section>"
        )
    return "\n".join(tables)


def _same_tensor_pair(bundle_a: RunBundle, bundle_b: RunBundle, key: str):
    torch = require_torch()
    if bundle_a.tensors is None or bundle_b.tensors is None:
        return None
    tensor_a = bundle_a.tensors.get(key)
    tensor_b = bundle_b.tensors.get(key)
    if not isinstance(tensor_a, torch.Tensor) or not isinstance(tensor_b, torch.Tensor):
        return None
    if tensor_a.shape != tensor_b.shape:
        return None
    return tensor_a.detach().cpu().float(), tensor_b.detach().cpu().float()


def _tensor_pair(bundle_a: RunBundle, bundle_b: RunBundle, key: str):
    torch = require_torch()
    if bundle_a.tensors is None or bundle_b.tensors is None:
        return None
    tensor_a = bundle_a.tensors.get(key)
    tensor_b = bundle_b.tensors.get(key)
    if not isinstance(tensor_a, torch.Tensor) or not isinstance(tensor_b, torch.Tensor):
        return None
    return tensor_a.detach().cpu().float(), tensor_b.detach().cpu().float()


def _coalesce_positive_int(*values: Any) -> int | None:
    candidates = []
    for value in values:
        try:
            if value is None:
                continue
            integer = int(value)
        except (TypeError, ValueError):
            continue
        if integer > 0:
            candidates.append(integer)
    if not candidates:
        return None
    return max(candidates)


def _common_compare_render_config(bundle_a: RunBundle, bundle_b: RunBundle) -> dict[str, Any]:
    config_a = bundle_a.metadata.get("adapter_config", {})
    config_b = bundle_b.metadata.get("adapter_config", {})
    return {
        "image_size": _coalesce_positive_int(config_a.get("image_size"), config_b.get("image_size")),
        "num_frames": _coalesce_positive_int(config_a.get("num_frames"), config_b.get("num_frames")),
        "resampling_rule": {
            "render_image_size": "max(image_size_a, image_size_b)",
            "render_num_frames": "max(num_frames_a, num_frames_b)",
            "repr_mixed_layout": "resampled token-norm maps on a shared grid",
            "predictor_mixed_layout": "resampled uncertainty, mask, and residual maps on a shared grid",
        },
    }


def _vector_to_patch_grid(vector):
    torch = require_torch()
    values = vector.detach().cpu().float().reshape(-1)
    side = int(round(math.sqrt(values.numel())))
    if side * side != values.numel():
        raise ValueError(f"cannot infer square patch grid from patch count {values.numel()}")
    return values.reshape(side, side)


def _top_abs_rows_2d(score_map, *, value_key: str, top_k: int = SUMMARY_TOP_K) -> list[dict[str, Any]]:
    torch = require_torch()
    scores = score_map.detach().cpu().float()
    height, width = scores.shape
    flat = scores.abs().reshape(-1)
    count = min(top_k, flat.numel())
    if count <= 0:
        return []
    values, indices = torch.topk(flat, k=count)
    rows = []
    for rank, (_, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        row = int(index // width)
        col = int(index % width)
        rows.append({"rank": rank, "row": row, "col": col, value_key: float(scores[row, col].item())})
    return rows


def _top_abs_rows_3d(score_volume, *, value_key: str, top_k: int = SUMMARY_TOP_K) -> list[dict[str, Any]]:
    torch = require_torch()
    scores = score_volume.detach().cpu().float()
    frames, height, width = scores.shape
    flat = scores.abs().reshape(-1)
    count = min(top_k, flat.numel())
    if count <= 0:
        return []
    values, indices = torch.topk(flat, k=count)
    rows = []
    frame_stride = height * width
    for rank, (_, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        frame = int(index // frame_stride)
        spatial = int(index % frame_stride)
        row = int(spatial // width)
        col = int(spatial % width)
        rows.append({"rank": rank, "frame": frame, "row": row, "col": col, value_key: float(scores[frame, row, col].item())})
    return rows


def _matched_delta_map_2d(
    records_a: dict[tuple[int, int], dict[str, Any]],
    records_b: dict[tuple[int, int], dict[str, Any]],
    shape: tuple[int, int],
):
    torch = require_torch()
    delta_map = torch.zeros(shape, dtype=torch.float32)
    for key in set(records_a) & set(records_b):
        row, col = key
        delta_map[row, col] = float(records_b[key]["residual_norm"]) - float(records_a[key]["residual_norm"])
    return delta_map


def _matched_delta_map_3d(
    records_a: dict[tuple[int, int, int], dict[str, Any]],
    records_b: dict[tuple[int, int, int], dict[str, Any]],
    shape: tuple[int, int, int],
):
    torch = require_torch()
    delta_map = torch.zeros(shape, dtype=torch.float32)
    for key in set(records_a) & set(records_b):
        time_index, row, col = key
        delta_map[time_index, row, col] = float(records_b[key]["residual_norm"]) - float(records_a[key]["residual_norm"])
    return delta_map


def _resample_score_map_2d(score_map, shape: tuple[int, int]):
    functional = require_module("torch.nn.functional", "pip install torch")
    scores = score_map.detach().cpu().float()
    if scores.ndim != 2:
        raise ValueError(f"expected 2D score map, got shape {tuple(scores.shape)}")
    resized = functional.interpolate(
        scores.unsqueeze(0).unsqueeze(0),
        size=shape,
        mode="bilinear",
        align_corners=False,
    )
    return resized[0, 0]


def _resample_score_volume_3d(score_volume, shape: tuple[int, int, int]):
    functional = require_module("torch.nn.functional", "pip install torch")
    scores = score_volume.detach().cpu().float()
    if scores.ndim != 3:
        raise ValueError(f"expected 3D score volume, got shape {tuple(scores.shape)}")
    resized = functional.interpolate(
        scores.unsqueeze(0).unsqueeze(0),
        size=shape,
        mode="trilinear",
        align_corners=False,
    )
    return resized[0, 0]


def _common_map_shape_2d(*maps) -> tuple[int, int] | None:
    shapes = [tuple(int(dim) for dim in item.shape[-2:]) for item in maps if hasattr(item, "ndim") and item.ndim >= 2]
    if not shapes:
        return None
    return (
        max(shape[0] for shape in shapes),
        max(shape[1] for shape in shapes),
    )


def _common_map_shape_3d(*maps) -> tuple[int, int, int] | None:
    shapes = [tuple(int(dim) for dim in item.shape[-3:]) for item in maps if hasattr(item, "ndim") and item.ndim >= 3]
    if not shapes:
        return None
    return (
        max(shape[0] for shape in shapes),
        max(shape[1] for shape in shapes),
        max(shape[2] for shape in shapes),
    )


def _shape_label(shape: tuple[int, ...]) -> str:
    return "x".join(str(int(dim)) for dim in shape)


def _dense_residual_map_2d(records: dict[tuple[int, int], dict[str, Any]], shape: tuple[int, int]):
    torch = require_torch()
    score_map = torch.zeros(shape, dtype=torch.float32)
    for (row, col), row_data in records.items():
        if 0 <= row < shape[0] and 0 <= col < shape[1]:
            score_map[row, col] = float(row_data["residual_norm"])
    return score_map


def _dense_residual_volume_3d(records: dict[tuple[int, int, int], dict[str, Any]], shape: tuple[int, int, int]):
    torch = require_torch()
    score_volume = torch.zeros(shape, dtype=torch.float32)
    for (time_index, row, col), row_data in records.items():
        if 0 <= time_index < shape[0] and 0 <= row < shape[1] and 0 <= col < shape[2]:
            score_volume[time_index, row, col] = float(row_data["residual_norm"])
    return score_volume


def _prepare_predictor_uncertainty_delta_2d(bundle_a: RunBundle, bundle_b: RunBundle) -> dict[str, Any] | None:
    uncertainty_pair = _tensor_pair(bundle_a, bundle_b, "uncertainty_map")
    if uncertainty_pair is None or uncertainty_pair[0].ndim < 3 or uncertainty_pair[1].ndim < 3:
        return None
    map_a = uncertainty_pair[0][0]
    map_b = uncertainty_pair[1][0]
    shape_a = tuple(int(dim) for dim in map_a.shape)
    shape_b = tuple(int(dim) for dim in map_b.shape)
    compare_mode = "exact"
    common_shape = shape_a
    if shape_a != shape_b:
        common_shape = _common_map_shape_2d(map_a, map_b)
        if common_shape is None:
            return None
        map_a = _resample_score_map_2d(map_a, common_shape)
        map_b = _resample_score_map_2d(map_b, common_shape)
        compare_mode = "resampled"
    return {
        "delta_map": map_b - map_a,
        "compare_mode": compare_mode,
        "shape_a": shape_a,
        "shape_b": shape_b,
        "common_shape": common_shape,
    }


def _prepare_predictor_uncertainty_delta_3d(bundle_a: RunBundle, bundle_b: RunBundle) -> dict[str, Any] | None:
    uncertainty_pair = _tensor_pair(bundle_a, bundle_b, "uncertainty_map")
    if uncertainty_pair is None or uncertainty_pair[0].ndim < 4 or uncertainty_pair[1].ndim < 4:
        return None
    volume_a = uncertainty_pair[0][0]
    volume_b = uncertainty_pair[1][0]
    shape_a = tuple(int(dim) for dim in volume_a.shape)
    shape_b = tuple(int(dim) for dim in volume_b.shape)
    compare_mode = "exact"
    common_shape = shape_a
    if shape_a != shape_b:
        common_shape = _common_map_shape_3d(volume_a, volume_b)
        if common_shape is None:
            return None
        volume_a = _resample_score_volume_3d(volume_a, common_shape)
        volume_b = _resample_score_volume_3d(volume_b, common_shape)
        compare_mode = "resampled"
    return {
        "delta_volume": volume_b - volume_a,
        "compare_mode": compare_mode,
        "shape_a": shape_a,
        "shape_b": shape_b,
        "common_shape": common_shape,
    }


def _prepare_predictor_residual_compare_2d(
    bundle_a: RunBundle,
    bundle_b: RunBundle,
    records_a: dict[tuple[int, int], dict[str, Any]],
    records_b: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any] | None:
    mask_pair = _tensor_pair(bundle_a, bundle_b, "mask_map")
    if mask_pair is None or mask_pair[0].ndim < 3 or mask_pair[1].ndim < 3:
        return None
    mask_a_native = mask_pair[0][0]
    mask_b_native = mask_pair[1][0]
    shape_a = tuple(int(dim) for dim in mask_a_native.shape)
    shape_b = tuple(int(dim) for dim in mask_b_native.shape)
    residual_a = _dense_residual_map_2d(records_a, shape_a)
    residual_b = _dense_residual_map_2d(records_b, shape_b)
    mask_a = mask_a_native.float()
    mask_b = mask_b_native.float()
    compare_mode = "exact"
    common_shape = shape_a
    if shape_a != shape_b:
        common_shape = _common_map_shape_2d(mask_a, mask_b, residual_a, residual_b)
        if common_shape is None:
            return None
        mask_a = _resample_score_map_2d(mask_a, common_shape)
        mask_b = _resample_score_map_2d(mask_b, common_shape)
        residual_a = _resample_score_map_2d(residual_a, common_shape)
        residual_b = _resample_score_map_2d(residual_b, common_shape)
        compare_mode = "resampled"
    support_a = mask_a > 0.5
    support_b = mask_b > 0.5
    matched_support = support_a & support_b
    union_support = support_a | support_b
    return {
        "compare_mode": compare_mode,
        "shape_a": shape_a,
        "shape_b": shape_b,
        "common_shape": common_shape,
        "mask_a": support_a,
        "mask_b": support_b,
        "matched_support": matched_support,
        "only_a": support_a & ~support_b,
        "only_b": support_b & ~support_a,
        "delta_map": (residual_b - residual_a) * matched_support.float(),
        "unique_a_map": residual_a * (support_a & ~support_b).float(),
        "unique_b_map": residual_b * (support_b & ~support_a).float(),
    }


def _prepare_predictor_residual_compare_3d(
    bundle_a: RunBundle,
    bundle_b: RunBundle,
    records_a: dict[tuple[int, int, int], dict[str, Any]],
    records_b: dict[tuple[int, int, int], dict[str, Any]],
) -> dict[str, Any] | None:
    mask_pair = _tensor_pair(bundle_a, bundle_b, "mask_map")
    if mask_pair is None or mask_pair[0].ndim < 4 or mask_pair[1].ndim < 4:
        return None
    mask_a_native = mask_pair[0][0]
    mask_b_native = mask_pair[1][0]
    shape_a = tuple(int(dim) for dim in mask_a_native.shape)
    shape_b = tuple(int(dim) for dim in mask_b_native.shape)
    residual_a = _dense_residual_volume_3d(records_a, shape_a)
    residual_b = _dense_residual_volume_3d(records_b, shape_b)
    mask_a = mask_a_native.float()
    mask_b = mask_b_native.float()
    compare_mode = "exact"
    common_shape = shape_a
    if shape_a != shape_b:
        common_shape = _common_map_shape_3d(mask_a, mask_b, residual_a, residual_b)
        if common_shape is None:
            return None
        mask_a = _resample_score_volume_3d(mask_a, common_shape)
        mask_b = _resample_score_volume_3d(mask_b, common_shape)
        residual_a = _resample_score_volume_3d(residual_a, common_shape)
        residual_b = _resample_score_volume_3d(residual_b, common_shape)
        compare_mode = "resampled"
    support_a = mask_a > 0.5
    support_b = mask_b > 0.5
    matched_support = support_a & support_b
    union_support = support_a | support_b
    return {
        "compare_mode": compare_mode,
        "shape_a": shape_a,
        "shape_b": shape_b,
        "common_shape": common_shape,
        "mask_a": support_a,
        "mask_b": support_b,
        "matched_support": matched_support,
        "only_a": support_a & ~support_b,
        "only_b": support_b & ~support_a,
        "delta_volume": (residual_b - residual_a) * matched_support.float(),
        "unique_a_volume": residual_a * (support_a & ~support_b).float(),
        "unique_b_volume": residual_b * (support_b & ~support_a).float(),
    }


def _predictor_compare_summary_rows_2d(
    bundle_a: RunBundle,
    bundle_b: RunBundle,
    records_a: dict[tuple[int, int], dict[str, Any]],
    records_b: dict[tuple[int, int], dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    residual_fields = _prepare_predictor_residual_compare_2d(bundle_a, bundle_b, records_a, records_b)
    if residual_fields is None:
        return [], {}
    uncertainty_fields = _prepare_predictor_uncertainty_delta_2d(bundle_a, bundle_b)
    matched_count = int(residual_fields["matched_support"].sum().item())
    union_count = int((residual_fields["mask_a"] | residual_fields["mask_b"]).sum().item())
    only_a_count = int(residual_fields["only_a"].sum().item())
    only_b_count = int(residual_fields["only_b"].sum().item())
    delta_map = residual_fields["delta_map"]
    row = {
        "compare_mode": residual_fields["compare_mode"],
        "grid_a": _shape_label(residual_fields["shape_a"]),
        "grid_b": _shape_label(residual_fields["shape_b"]),
        "common_grid": _shape_label(residual_fields["common_shape"]),
        "matched_support": matched_count,
        "union_support": union_count,
        "overlap_fraction": float(matched_count / union_count) if union_count > 0 else None,
        "only_a_support": only_a_count,
        "only_b_support": only_b_count,
        "mean_abs_residual_delta": float(delta_map.abs().sum().item() / matched_count) if matched_count > 0 else None,
        "max_abs_residual_delta": float(delta_map.abs().amax().item()) if delta_map.numel() > 0 else None,
    }
    metrics = {
        "predictor_overlap_fraction": row["overlap_fraction"],
        "predictor_mean_abs_residual_delta": row["mean_abs_residual_delta"],
        "predictor_max_abs_residual_delta": row["max_abs_residual_delta"],
        "predictor_resampled_grid_a": None,
        "predictor_resampled_grid_b": None,
        "predictor_resampled_common_grid": None,
    }
    if residual_fields["compare_mode"] == "resampled":
        metrics["predictor_resampled_grid_a"] = _shape_label(residual_fields["shape_a"])
        metrics["predictor_resampled_grid_b"] = _shape_label(residual_fields["shape_b"])
        metrics["predictor_resampled_common_grid"] = _shape_label(residual_fields["common_shape"])
    if uncertainty_fields is not None:
        uncertainty_delta = uncertainty_fields["delta_map"]
        row["uncertainty_compare_mode"] = uncertainty_fields["compare_mode"]
        row["mean_abs_uncertainty_delta"] = float(uncertainty_delta.abs().mean().item())
        row["max_abs_uncertainty_delta"] = float(uncertainty_delta.abs().amax().item()) if uncertainty_delta.numel() > 0 else None
        metrics["predictor_mean_abs_uncertainty_delta"] = row["mean_abs_uncertainty_delta"]
        metrics["predictor_max_abs_uncertainty_delta"] = row["max_abs_uncertainty_delta"]
    return [row], {key: value for key, value in metrics.items() if value is not None}


def _predictor_compare_summary_rows_3d(
    bundle_a: RunBundle,
    bundle_b: RunBundle,
    records_a: dict[tuple[int, int, int], dict[str, Any]],
    records_b: dict[tuple[int, int, int], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    residual_fields = _prepare_predictor_residual_compare_3d(bundle_a, bundle_b, records_a, records_b)
    if residual_fields is None:
        return [], [], {}
    uncertainty_fields = _prepare_predictor_uncertainty_delta_3d(bundle_a, bundle_b)
    matched_count = int(residual_fields["matched_support"].sum().item())
    union_count = int((residual_fields["mask_a"] | residual_fields["mask_b"]).sum().item())
    only_a_count = int(residual_fields["only_a"].sum().item())
    only_b_count = int(residual_fields["only_b"].sum().item())
    delta_volume = residual_fields["delta_volume"]
    row = {
        "compare_mode": residual_fields["compare_mode"],
        "grid_a": _shape_label(residual_fields["shape_a"]),
        "grid_b": _shape_label(residual_fields["shape_b"]),
        "common_grid": _shape_label(residual_fields["common_shape"]),
        "matched_support": matched_count,
        "union_support": union_count,
        "overlap_fraction": float(matched_count / union_count) if union_count > 0 else None,
        "only_a_support": only_a_count,
        "only_b_support": only_b_count,
        "mean_abs_residual_delta": float(delta_volume.abs().sum().item() / matched_count) if matched_count > 0 else None,
        "max_abs_residual_delta": float(delta_volume.abs().amax().item()) if delta_volume.numel() > 0 else None,
    }
    band_rows = [
        {"compare_mode": residual_fields["compare_mode"], **item}
        for item in _temporal_band_rows_3d(delta_volume)
    ]
    metrics = {
        "predictor_overlap_fraction": row["overlap_fraction"],
        "predictor_mean_abs_residual_delta": row["mean_abs_residual_delta"],
        "predictor_max_abs_residual_delta": row["max_abs_residual_delta"],
        "predictor_resampled_grid_a": None,
        "predictor_resampled_grid_b": None,
        "predictor_resampled_common_grid": None,
    }
    if residual_fields["compare_mode"] == "resampled":
        metrics["predictor_resampled_grid_a"] = _shape_label(residual_fields["shape_a"])
        metrics["predictor_resampled_grid_b"] = _shape_label(residual_fields["shape_b"])
        metrics["predictor_resampled_common_grid"] = _shape_label(residual_fields["common_shape"])
    if uncertainty_fields is not None:
        uncertainty_delta = uncertainty_fields["delta_volume"]
        row["uncertainty_compare_mode"] = uncertainty_fields["compare_mode"]
        row["mean_abs_uncertainty_delta"] = float(uncertainty_delta.abs().mean().item())
        row["max_abs_uncertainty_delta"] = float(uncertainty_delta.abs().amax().item()) if uncertainty_delta.numel() > 0 else None
        metrics["predictor_mean_abs_uncertainty_delta"] = row["mean_abs_uncertainty_delta"]
        metrics["predictor_max_abs_uncertainty_delta"] = row["max_abs_uncertainty_delta"]
    return [row], band_rows, {key: value for key, value in metrics.items() if value is not None}


def _bundle_layer_ids(bundle: RunBundle, layer_count: int) -> list[int]:
    adapter_config = bundle.metadata.get("adapter_config", {})
    layer_indices = adapter_config.get("layer_indices")
    if isinstance(layer_indices, list) and len(layer_indices) == layer_count:
        try:
            return [int(value) for value in layer_indices]
        except (TypeError, ValueError):
            pass
    return list(range(layer_count))


def _shared_layer_pairs(bundle_a: RunBundle, bundle_b: RunBundle, *, count_a: int, count_b: int) -> list[tuple[int, int, int]]:
    layer_ids_a = _bundle_layer_ids(bundle_a, count_a)
    layer_ids_b = _bundle_layer_ids(bundle_b, count_b)
    index_by_layer_b = {layer_id: index for index, layer_id in enumerate(layer_ids_b)}
    pairs = []
    for index_a, layer_id in enumerate(layer_ids_a):
        index_b = index_by_layer_b.get(layer_id)
        if index_b is not None:
            pairs.append((index_a, index_b, layer_id))
    return pairs


def _unique_score_map_2d(
    records: dict[tuple[int, int], dict[str, Any]],
    other_records: dict[tuple[int, int], dict[str, Any]],
    shape: tuple[int, int],
):
    torch = require_torch()
    score_map = torch.zeros(shape, dtype=torch.float32)
    for row, col in set(records) - set(other_records):
        score_map[row, col] = float(records[(row, col)]["residual_norm"])
    return score_map


def _unique_score_map_3d(
    records: dict[tuple[int, int, int], dict[str, Any]],
    other_records: dict[tuple[int, int, int], dict[str, Any]],
    shape: tuple[int, int, int],
):
    torch = require_torch()
    score_map = torch.zeros(shape, dtype=torch.float32)
    for time_index, row, col in set(records) - set(other_records):
        score_map[time_index, row, col] = float(records[(time_index, row, col)]["residual_norm"])
    return score_map


def _top_unique_rows_2d(
    records: dict[tuple[int, int], dict[str, Any]],
    other_records: dict[tuple[int, int], dict[str, Any]],
    *,
    top_k: int = SUMMARY_TOP_K,
) -> list[dict[str, Any]]:
    rows = [records[key] for key in (set(records) - set(other_records))]
    rows.sort(key=lambda item: item["residual_norm"], reverse=True)
    return [
        {
            "rank": rank,
            "row": int(row["row"]),
            "col": int(row["col"]),
            "token": int(row["token"]),
            "residual_norm": float(row["residual_norm"]),
            "cosine": float(row["cosine"]),
        }
        for rank, row in enumerate(rows[:top_k], start=1)
    ]


def _top_unique_rows_3d(
    records: dict[tuple[int, int, int], dict[str, Any]],
    other_records: dict[tuple[int, int, int], dict[str, Any]],
    *,
    top_k: int = SUMMARY_TOP_K,
) -> list[dict[str, Any]]:
    rows = [records[key] for key in (set(records) - set(other_records))]
    rows.sort(key=lambda item: item["residual_norm"], reverse=True)
    return [
        {
            "rank": rank,
            "time_index": int(row["time_index"]),
            "frame_start": int(row["frame_start"]),
            "frame_end": int(row["frame_end"]),
            "row": int(row["row"]),
            "col": int(row["col"]),
            "token": int(row["token"]),
            "residual_norm": float(row["residual_norm"]),
            "cosine": float(row["cosine"]),
        }
        for rank, row in enumerate(rows[:top_k], start=1)
    ]


def _render_temporal_signed_overlay_pair(
    overlay_dir: Path,
    base_frames,
    score_volume,
    *,
    stem: str,
    overlay_title: str,
    heatmap_title: str,
    mode: str,
    metadata: dict[str, Any],
) -> list[OverlayArtifact]:
    overlay_frames = []
    heatmap_frames = []
    frame_height, frame_width = base_frames[0].shape[:2]
    functional = require_module("torch.nn.functional", "pip install torch")
    for base_frame, score_map in zip(base_frames, score_volume):
        resized = functional.interpolate(
            score_map.unsqueeze(0).unsqueeze(0),
            size=(frame_height, frame_width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        heatmap_rgb = _signed_score_map_to_rgb(resized)
        _, magnitude = _normalize_signed_score_map(resized)
        overlay_frames.append(_blend_overlay(base_frame, heatmap_rgb, magnitude.numpy() * 0.82))
        heatmap_frames.append(heatmap_rgb)
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    heatmap_path = overlay_dir / f"{stem}_heatmap.png"
    _save_image(_make_contact_sheet(overlay_frames), overlay_path)
    _save_image(_make_contact_sheet(heatmap_frames), heatmap_path)
    return [
        OverlayArtifact(
            name=f"{stem}_overlay",
            mode=mode,
            path=str(overlay_path),
            title=overlay_title,
            metadata=metadata,
        ),
        OverlayArtifact(
            name=f"{stem}_heatmap",
            mode="heatmap",
            path=str(heatmap_path),
            title=heatmap_title,
            metadata=metadata,
        ),
    ]


def _render_temporal_scalar_overlay_pair(
    overlay_dir: Path,
    base_frames,
    score_volume,
    *,
    stem: str,
    overlay_title: str,
    heatmap_title: str,
    mode: str,
    metadata: dict[str, Any],
) -> list[OverlayArtifact]:
    overlay_frames = []
    heatmap_frames = []
    frame_height, frame_width = base_frames[0].shape[:2]
    functional = require_module("torch.nn.functional", "pip install torch")
    for base_frame, score_map in zip(base_frames, score_volume):
        resized = functional.interpolate(
            score_map.unsqueeze(0).unsqueeze(0),
            size=(frame_height, frame_width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        heatmap_rgb = _score_map_to_rgb(resized)
        overlay_frames.append(_blend_overlay(base_frame, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78))
        heatmap_frames.append(heatmap_rgb)
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    heatmap_path = overlay_dir / f"{stem}_heatmap.png"
    _save_image(_make_contact_sheet(overlay_frames), overlay_path)
    _save_image(_make_contact_sheet(heatmap_frames), heatmap_path)
    return [
        OverlayArtifact(
            name=f"{stem}_overlay",
            mode=mode,
            path=str(overlay_path),
            title=overlay_title,
            metadata=metadata,
        ),
        OverlayArtifact(
            name=f"{stem}_heatmap",
            mode="heatmap",
            path=str(heatmap_path),
            title=heatmap_title,
            metadata=metadata,
        ),
    ]


def _render_temporal_mask_overlay(
    overlay_dir: Path,
    base_frames,
    mask_volume,
    *,
    stem: str,
    title: str,
    metadata: dict[str, Any],
) -> OverlayArtifact:
    overlay_frames = []
    frame_height, frame_width = base_frames[0].shape[:2]
    functional = require_module("torch.nn.functional", "pip install torch")
    for base_frame, mask_map in zip(base_frames, mask_volume):
        resized = functional.interpolate(
            mask_map.unsqueeze(0).unsqueeze(0),
            size=(frame_height, frame_width),
            mode="nearest",
        )[0, 0]
        mask_rgb = _mask_map_to_rgb(resized > 0.25)
        overlay_frames.append(_blend_overlay(base_frame, mask_rgb, (resized.numpy() > 0.25).astype(float) * 0.55))
    overlay_path = overlay_dir / f"{stem}.png"
    _save_image(_make_contact_sheet(overlay_frames), overlay_path)
    return OverlayArtifact(
        name=stem,
        mode="mask",
        path=str(overlay_path),
        title=title,
        metadata=metadata,
    )


def _patch_delta_map_from_context(context_a, context_b):
    torch = require_torch()
    tokens_a = context_a[0].detach().cpu().float()
    tokens_b = context_b[0].detach().cpu().float()
    if tokens_a.shape != tokens_b.shape or tokens_a.ndim != 2:
        return None
    delta = tokens_b - tokens_a
    if tokens_a.shape[0] > 1:
        patch_tokens = delta[1:]
        side = int(round(math.sqrt(patch_tokens.shape[0])))
        if side * side == patch_tokens.shape[0]:
            return torch.linalg.vector_norm(patch_tokens, dim=-1).reshape(side, side)
    side = int(round(math.sqrt(delta.shape[0])))
    if side * side == delta.shape[0]:
        return torch.linalg.vector_norm(delta, dim=-1).reshape(side, side)
    return None


def _patch_score_map_from_context(context_tokens):
    torch = require_torch()
    tokens = context_tokens[0].detach().cpu().float()
    if tokens.ndim != 2:
        return None
    if tokens.shape[0] > 1:
        patch_norms = torch.linalg.vector_norm(tokens[1:], dim=-1)
        side = int(round(math.sqrt(patch_norms.shape[0])))
        if side * side == patch_norms.shape[0]:
            return patch_norms.reshape(side, side)
    patch_norms = torch.linalg.vector_norm(tokens, dim=-1)
    side = int(round(math.sqrt(patch_norms.shape[0])))
    if side * side == patch_norms.shape[0]:
        return patch_norms.reshape(side, side)
    return None


def _resampled_patch_delta_map(context_a, context_b):
    map_a = _patch_score_map_from_context(context_a)
    map_b = _patch_score_map_from_context(context_b)
    if map_a is None or map_b is None:
        return None
    target_shape = (
        max(int(map_a.shape[0]), int(map_b.shape[0])),
        max(int(map_a.shape[1]), int(map_b.shape[1])),
    )
    return _resample_score_map_2d(map_b, target_shape) - _resample_score_map_2d(map_a, target_shape)


def _token_delta_volume_from_sequence(token_tensor_a, token_tensor_b, bundle: RunBundle):
    torch = require_torch()
    tokens_a = token_tensor_a[0].detach().cpu().float()
    tokens_b = token_tensor_b[0].detach().cpu().float()
    if tokens_a.shape != tokens_b.shape or tokens_a.ndim != 2:
        return None

    inferred = _infer_video_token_grid(bundle, int(tokens_a.shape[0]))
    if inferred is None:
        return None

    time_tokens, grid_height, grid_width = inferred
    delta = tokens_b - tokens_a
    return torch.linalg.vector_norm(delta, dim=-1).reshape(time_tokens, grid_height, grid_width)


def _infer_video_token_grid(bundle: RunBundle, token_count: int) -> tuple[int, int, int] | None:
    sample_shape = bundle.metadata.get("sample_shape", [])
    adapter_config = bundle.metadata.get("adapter_config", {})
    if len(sample_shape) < 5:
        return None
    frames = int(sample_shape[1])
    height = int(sample_shape[3])
    width = int(sample_shape[4])
    patch_size = int(adapter_config.get("patch_size", 16))
    tubelet_size = int(adapter_config.get("tubelet_size", 1))
    total_time_tokens = max(1, frames // max(1, tubelet_size))
    grid_height = height // patch_size
    grid_width = width // patch_size
    spatial_tokens = grid_height * grid_width
    if spatial_tokens <= 0 or token_count <= 0 or token_count % spatial_tokens != 0:
        return None
    time_tokens = token_count // spatial_tokens
    if time_tokens <= 0 or time_tokens > total_time_tokens:
        return None
    return time_tokens, grid_height, grid_width


def _token_score_volume_from_sequence(token_tensor, bundle: RunBundle):
    torch = require_torch()
    tokens = token_tensor[0].detach().cpu().float()
    if tokens.ndim != 2:
        return None

    inferred = _infer_video_token_grid(bundle, int(tokens.shape[0]))
    if inferred is not None:
        time_tokens, grid_height, grid_width = inferred
        token_values = torch.linalg.vector_norm(tokens, dim=-1)
        return token_values.reshape(time_tokens, grid_height, grid_width)

    inferred_with_cls = _infer_video_token_grid(bundle, int(tokens.shape[0] - 1))
    if inferred_with_cls is None:
        return None
    time_tokens, grid_height, grid_width = inferred_with_cls
    token_values = torch.linalg.vector_norm(tokens[1:], dim=-1)
    return token_values.reshape(time_tokens, grid_height, grid_width)


def _resampled_token_delta_volume(
    token_tensor_a,
    bundle_a: RunBundle,
    token_tensor_b,
    bundle_b: RunBundle,
):
    volume_a = _token_score_volume_from_sequence(token_tensor_a, bundle_a)
    volume_b = _token_score_volume_from_sequence(token_tensor_b, bundle_b)
    if volume_a is None or volume_b is None:
        return None
    target_shape = (
        max(int(volume_a.shape[0]), int(volume_b.shape[0])),
        max(int(volume_a.shape[1]), int(volume_b.shape[1])),
        max(int(volume_a.shape[2]), int(volume_b.shape[2])),
    )
    return _resample_score_volume_3d(volume_b, target_shape) - _resample_score_volume_3d(volume_a, target_shape)


def _mean_frame_rgb(base_frames):
    first_frame = base_frames[0].astype("float32")
    if len(base_frames) == 1:
        return first_frame.astype("uint8")
    accumulator = first_frame
    for frame in base_frames[1:]:
        accumulator = accumulator + frame.astype("float32")
    return (accumulator / float(len(base_frames))).clip(0, 255).astype("uint8")


def _render_signed_labeled_contact_sheet(
    overlay_dir: Path,
    base_rgb,
    score_maps,
    *,
    stem: str,
    overlay_title: str,
    heatmap_title: str,
    mode: str,
    metadata: dict[str, Any],
    label_prefix: str = "Layer",
    labels: list[str] | None = None,
) -> list[OverlayArtifact]:
    heatmaps = []
    overlays = []
    for index, score_map in enumerate(score_maps, start=1):
        label = labels[index - 1] if labels is not None and index - 1 < len(labels) else f"{label_prefix} {index}"
        resized = _resize_score_map(score_map, base_rgb.shape[0], base_rgb.shape[1])
        heatmap_rgb = _signed_score_map_to_rgb(resized)
        _, magnitude = _normalize_signed_score_map(resized)
        overlay_rgb = _blend_overlay(base_rgb, heatmap_rgb, magnitude.numpy() * 0.82)
        heatmaps.append((label, heatmap_rgb))
        overlays.append((label, overlay_rgb))
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    heatmap_path = overlay_dir / f"{stem}_heatmap.png"
    _save_image(_make_labeled_contact_sheet(overlays), overlay_path)
    _save_image(_make_labeled_contact_sheet(heatmaps), heatmap_path)
    return [
        OverlayArtifact(
            name=f"{stem}_overlay",
            mode=mode,
            path=str(overlay_path),
            title=overlay_title,
            metadata=metadata,
        ),
        OverlayArtifact(
            name=f"{stem}_heatmap",
            mode="heatmap",
            path=str(heatmap_path),
            title=heatmap_title,
            metadata=metadata,
        ),
    ]


def _render_scalar_labeled_contact_sheet(
    overlay_dir: Path,
    base_rgb,
    score_maps,
    *,
    stem: str,
    overlay_title: str,
    heatmap_title: str,
    mode: str,
    metadata: dict[str, Any],
    label_prefix: str = "Layer",
    labels: list[str] | None = None,
) -> list[OverlayArtifact]:
    heatmaps = []
    overlays = []
    for index, score_map in enumerate(score_maps, start=1):
        label = labels[index - 1] if labels is not None and index - 1 < len(labels) else f"{label_prefix} {index}"
        resized = _resize_score_map(score_map, base_rgb.shape[0], base_rgb.shape[1])
        heatmap_rgb = _score_map_to_rgb(resized)
        overlay_rgb = _blend_overlay(base_rgb, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78)
        heatmaps.append((label, heatmap_rgb))
        overlays.append((label, overlay_rgb))
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    heatmap_path = overlay_dir / f"{stem}_heatmap.png"
    _save_image(_make_labeled_contact_sheet(overlays), overlay_path)
    _save_image(_make_labeled_contact_sheet(heatmaps), heatmap_path)
    return [
        OverlayArtifact(
            name=f"{stem}_overlay",
            mode=mode,
            path=str(overlay_path),
            title=overlay_title,
            metadata=metadata,
        ),
        OverlayArtifact(
            name=f"{stem}_heatmap",
            mode="heatmap",
            path=str(heatmap_path),
            title=heatmap_title,
            metadata=metadata,
        ),
    ]


def _signed_progression_rows_2d(score_maps, *, label: str = "layer", labels: list[int | str] | None = None) -> list[dict[str, Any]]:
    torch = require_torch()
    rows = []
    previous = None
    for index, score_map in enumerate(score_maps, start=1):
        scores = score_map.detach().cpu().float()
        height, width = scores.shape
        flat_abs = scores.abs().reshape(-1)
        if flat_abs.numel() == 0:
            continue
        peak_abs_delta, peak_index = torch.max(flat_abs, dim=0)
        peak_row = int(peak_index.item() // width)
        peak_col = int(peak_index.item() % width)
        row = {
            label: labels[index - 1] if labels is not None and index - 1 < len(labels) else int(index),
            "peak_row": peak_row,
            "peak_col": peak_col,
            "peak_delta": float(scores[peak_row, peak_col].item()),
            "peak_abs_delta": float(peak_abs_delta.item()),
            "mean_abs_delta": float(scores.abs().mean().item()),
            "mean_signed_delta": float(scores.mean().item()),
        }
        row["mean_abs_delta_from_prev"] = (
            float((scores - previous).abs().mean().item()) if previous is not None else None
        )
        rows.append(row)
        previous = scores
    return rows


def _scalar_progression_rows_3d(score_volumes, *, label: str = "layer", labels: list[int | str] | None = None) -> list[dict[str, Any]]:
    torch = require_torch()
    rows = []
    previous = None
    for index, score_volume in enumerate(score_volumes, start=1):
        scores = score_volume.detach().cpu().float()
        frame_count, height, width = scores.shape
        flat = scores.reshape(-1)
        if flat.numel() == 0:
            continue
        flat_abs = scores.abs().reshape(-1)
        peak_abs_value, peak_abs_index = torch.max(flat_abs, dim=0)
        peak_index = int(peak_abs_index.item())
        frame_stride = height * width
        peak_frame = int(peak_index // frame_stride)
        spatial_index = int(peak_index % frame_stride)
        peak_row = int(spatial_index // width)
        peak_col = int(spatial_index % width)
        row = {
            label: labels[index - 1] if labels is not None and index - 1 < len(labels) else int(index),
            "peak_frame": peak_frame,
            "peak_row": peak_row,
            "peak_col": peak_col,
            "peak_delta": float(scores[peak_frame, peak_row, peak_col].item()),
            "peak_abs_delta": float(peak_abs_value.item()),
            "mean_delta": float(scores.mean().item()),
            "mean_abs_delta": float(scores.abs().mean().item()),
        }
        row["mean_abs_delta_from_prev"] = (
            float((scores - previous).abs().mean().item()) if previous is not None else None
        )
        rows.append(row)
        previous = scores
    return rows


def _frame_profile_rows_3d(score_volume, *, label: str = "frame") -> list[dict[str, Any]]:
    torch = require_torch()
    scores = score_volume.detach().cpu().float()
    if scores.ndim != 3:
        return []
    _, height, width = scores.shape
    rows = []
    for frame_index in range(int(scores.shape[0])):
        frame_scores = scores[frame_index]
        flat_abs = frame_scores.abs().reshape(-1)
        if flat_abs.numel() <= 0:
            continue
        peak_abs_value, peak_abs_index = torch.max(flat_abs, dim=0)
        peak_index = int(peak_abs_index.item())
        peak_row = int(peak_index // width)
        peak_col = int(peak_index % width)
        rows.append(
            {
                label: frame_index,
                "peak_row": peak_row,
                "peak_col": peak_col,
                "peak_delta": float(frame_scores[peak_row, peak_col].item()),
                "peak_abs_delta": float(peak_abs_value.item()),
                "mean_delta": float(frame_scores.mean().item()),
                "mean_abs_delta": float(frame_scores.abs().mean().item()),
            }
        )
    return rows


def _temporal_band_ranges(frame_count: int, *, labels: tuple[str, ...] = ("early", "mid", "late")) -> list[tuple[str, int, int]]:
    if frame_count <= 0:
        return []
    band_count = max(1, len(labels))
    boundaries = [round(index * frame_count / band_count) for index in range(band_count + 1)]
    ranges = []
    for index, label in enumerate(labels):
        start = int(boundaries[index])
        end_exclusive = int(boundaries[index + 1])
        if end_exclusive <= start:
            end_exclusive = min(frame_count, start + 1)
        ranges.append((label, start, max(start, end_exclusive - 1)))
    return ranges


def _temporal_band_rows_3d(score_volume, *, band_labels: tuple[str, ...] = ("early", "mid", "late")) -> list[dict[str, Any]]:
    torch = require_torch()
    scores = score_volume.detach().cpu().float()
    if scores.ndim != 3:
        return []
    _, height, width = scores.shape
    rows = []
    for label, frame_start, frame_end in _temporal_band_ranges(int(scores.shape[0]), labels=band_labels):
        band_scores = scores[frame_start : frame_end + 1]
        flat_abs = band_scores.abs().reshape(-1)
        if flat_abs.numel() <= 0:
            continue
        peak_abs_value, peak_abs_index = torch.max(flat_abs, dim=0)
        peak_index = int(peak_abs_index.item())
        band_frame_count = int(band_scores.shape[0])
        frame_stride = height * width
        local_frame = int(peak_index // frame_stride)
        spatial_index = int(peak_index % frame_stride)
        peak_row = int(spatial_index // width)
        peak_col = int(spatial_index % width)
        peak_frame = frame_start + local_frame
        rows.append(
            {
                "band": label,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "peak_frame": peak_frame,
                "peak_row": peak_row,
                "peak_col": peak_col,
                "peak_delta": float(scores[peak_frame, peak_row, peak_col].item()),
                "peak_abs_delta": float(peak_abs_value.item()),
                "mean_delta": float(band_scores.mean().item()),
                "mean_abs_delta": float(band_scores.abs().mean().item()),
            }
        )
    return rows


def _predictor_compare_overlays_2d(
    overlay_dir: Path,
    sample_tensor,
    bundle_a: RunBundle,
    bundle_b: RunBundle,
    records_a: dict[tuple[int, int], dict[str, Any]],
    records_b: dict[tuple[int, int], dict[str, Any]],
) -> tuple[list[OverlayArtifact], list[OverlaySummary], list[str]]:
    artifacts: list[OverlayArtifact] = []
    summaries: list[OverlaySummary] = []
    warnings: list[str] = []
    base_rgb = _tensor_to_rgb_array(sample_tensor[0])

    uncertainty_fields = _prepare_predictor_uncertainty_delta_2d(bundle_a, bundle_b)
    if uncertainty_fields is not None:
        delta_map = uncertainty_fields["delta_map"]
        if uncertainty_fields["compare_mode"] == "resampled":
            warnings.append(
                "uncertainty_map layouts differed; used resampled uncertainty compare "
                f"on shared grid { _shape_label(uncertainty_fields['common_shape']) }"
            )
        artifacts.extend(
            _render_signed_overlay_pair(
                overlay_dir,
                base_rgb,
                delta_map,
                stem="uncertainty_delta",
                overlay_title="Uncertainty Delta Overlay",
                heatmap_title="Uncertainty Delta Heatmap",
                mode="compare_delta",
                metadata={
                    "source": "uncertainty_map",
                    "delta": "b_minus_a",
                    "compare_mode": uncertainty_fields["compare_mode"],
                    "grid_a": _shape_label(uncertainty_fields["shape_a"]),
                    "grid_b": _shape_label(uncertainty_fields["shape_b"]),
                    "common_grid": _shape_label(uncertainty_fields["common_shape"]),
                },
            )
        )
        summaries.append(
            OverlaySummary(
                name="top_uncertainty_deltas",
                title="Top Uncertainty Deltas",
                columns=["rank", "row", "col", "delta"],
                rows=_top_abs_rows_2d(delta_map, value_key="delta"),
                metadata={
                    "source": "uncertainty_map",
                    "delta": "b_minus_a",
                    "compare_mode": uncertainty_fields["compare_mode"],
                },
            )
        )
    else:
        warnings.append("uncertainty_map tensors are unavailable; uncertainty delta overlay skipped")

    residual_fields = _prepare_predictor_residual_compare_2d(bundle_a, bundle_b, records_a, records_b)
    if residual_fields is not None:
        only_a = residual_fields["only_a"]
        only_b = residual_fields["only_b"]
        unique_a_map = residual_fields["unique_a_map"]
        unique_b_map = residual_fields["unique_b_map"]
        if residual_fields["compare_mode"] == "resampled":
            warnings.append(
                "predictor mask layouts differed; used resampled residual compare "
                f"on shared grid { _shape_label(residual_fields['common_shape']) }"
            )
        if bool(only_a.any()):
            artifacts.append(
                _render_mask_overlay(
                    overlay_dir,
                    base_rgb,
                    only_a.float(),
                    stem="unique_mask_a",
                    title="Positions Only In Run A",
                    metadata={
                        "source": "mask_map",
                        "run": "a",
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
        if bool(unique_a_map.abs().amax() > 0):
            artifacts.extend(
                _render_scalar_overlay_pair(
                    overlay_dir,
                    base_rgb,
                    unique_a_map,
                    stem="unique_residual_a",
                    overlay_title="Unique Residual Hotspots In Run A",
                    heatmap_title="Unique Residual Heatmap In Run A",
                    mode="compare_unique",
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "a",
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
            if residual_fields["compare_mode"] == "resampled":
                unique_rows_a = _top_abs_rows_2d(unique_a_map, value_key="residual_norm")
                unique_columns_a = ["rank", "row", "col", "residual_norm"]
            else:
                unique_rows_a = _top_unique_rows_2d(records_a, records_b)
                unique_columns_a = ["rank", "row", "col", "token", "residual_norm", "cosine"]
            summaries.append(
                OverlaySummary(
                    name="top_unique_residual_a",
                    title="Top Unique Residual Hotspots In Run A",
                    columns=unique_columns_a,
                    rows=unique_rows_a,
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "a",
                        "compare_mode": residual_fields["compare_mode"],
                    },
                )
            )
        if bool(only_b.any()):
            artifacts.append(
                _render_mask_overlay(
                    overlay_dir,
                    base_rgb,
                    only_b.float(),
                    stem="unique_mask_b",
                    title="Positions Only In Run B",
                    metadata={
                        "source": "mask_map",
                        "run": "b",
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
        if bool(unique_b_map.abs().amax() > 0):
            artifacts.extend(
                _render_scalar_overlay_pair(
                    overlay_dir,
                    base_rgb,
                    unique_b_map,
                    stem="unique_residual_b",
                    overlay_title="Unique Residual Hotspots In Run B",
                    heatmap_title="Unique Residual Heatmap In Run B",
                    mode="compare_unique",
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "b",
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
            if residual_fields["compare_mode"] == "resampled":
                unique_rows_b = _top_abs_rows_2d(unique_b_map, value_key="residual_norm")
                unique_columns_b = ["rank", "row", "col", "residual_norm"]
            else:
                unique_rows_b = _top_unique_rows_2d(records_b, records_a)
                unique_columns_b = ["rank", "row", "col", "token", "residual_norm", "cosine"]
            summaries.append(
                OverlaySummary(
                    name="top_unique_residual_b",
                    title="Top Unique Residual Hotspots In Run B",
                    columns=unique_columns_b,
                    rows=unique_rows_b,
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "b",
                        "compare_mode": residual_fields["compare_mode"],
                    },
                )
            )

        delta_map = residual_fields["delta_map"]
        if bool(delta_map.abs().amax() > 0):
            artifacts.extend(
                _render_signed_overlay_pair(
                    overlay_dir,
                    base_rgb,
                    delta_map,
                    stem="residual_delta",
                    overlay_title="Residual Delta Overlay",
                    heatmap_title="Residual Delta Heatmap",
                    mode="compare_delta",
                    metadata={
                        "source": "residual",
                        "delta": "b_minus_a",
                        "scope": "matched_positions",
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
            summaries.append(
                OverlaySummary(
                    name="top_residual_deltas",
                    title="Top Residual Deltas",
                    columns=["rank", "row", "col", "delta"],
                    rows=_top_abs_rows_2d(delta_map, value_key="delta"),
                    metadata={
                        "source": "residual",
                        "delta": "b_minus_a",
                        "scope": "matched_positions",
                        "compare_mode": residual_fields["compare_mode"],
                    },
                )
            )
    else:
        warnings.append("mask_map tensors are unavailable; mask-based compare overlays skipped")

    return artifacts, summaries, warnings


def _predictor_compare_overlays_3d(
    overlay_dir: Path,
    sample_tensor,
    bundle_a: RunBundle,
    bundle_b: RunBundle,
    records_a: dict[tuple[int, int, int], dict[str, Any]],
    records_b: dict[tuple[int, int, int], dict[str, Any]],
) -> tuple[list[OverlayArtifact], list[OverlaySummary], list[str]]:
    artifacts: list[OverlayArtifact] = []
    summaries: list[OverlaySummary] = []
    warnings: list[str] = []
    frames = sample_tensor[0]
    base_frames = [_tensor_to_rgb_array(frame) for frame in frames]
    frame_count = len(base_frames)

    uncertainty_fields = _prepare_predictor_uncertainty_delta_3d(bundle_a, bundle_b)
    if uncertainty_fields is not None:
        delta_map = _align_temporal_maps(uncertainty_fields["delta_volume"], frame_count)
        if uncertainty_fields["compare_mode"] == "resampled":
            warnings.append(
                "temporal uncertainty layouts differed; used resampled uncertainty compare "
                f"on shared grid { _shape_label(uncertainty_fields['common_shape']) }"
            )
        artifacts.extend(
            _render_temporal_signed_overlay_pair(
                overlay_dir,
                base_frames,
                delta_map,
                stem="uncertainty_delta",
                overlay_title="Temporal Uncertainty Delta Overlay",
                heatmap_title="Temporal Uncertainty Delta Heatmap",
                mode="compare_delta",
                metadata={
                    "source": "uncertainty_map",
                    "delta": "b_minus_a",
                    "frames": frame_count,
                    "compare_mode": uncertainty_fields["compare_mode"],
                    "grid_a": _shape_label(uncertainty_fields["shape_a"]),
                    "grid_b": _shape_label(uncertainty_fields["shape_b"]),
                    "common_grid": _shape_label(uncertainty_fields["common_shape"]),
                },
            )
        )
        summaries.append(
            OverlaySummary(
                name="top_temporal_uncertainty_deltas",
                title="Top Temporal Uncertainty Deltas",
                columns=["rank", "frame", "row", "col", "delta"],
                rows=_top_abs_rows_3d(delta_map, value_key="delta"),
                metadata={
                    "source": "uncertainty_map",
                    "delta": "b_minus_a",
                    "compare_mode": uncertainty_fields["compare_mode"],
                },
            )
        )
    else:
        warnings.append("uncertainty_map tensors are unavailable; temporal uncertainty delta overlay skipped")

    residual_fields = _prepare_predictor_residual_compare_3d(bundle_a, bundle_b, records_a, records_b)
    if residual_fields is not None:
        mask_a = _align_temporal_maps(residual_fields["mask_a"].float(), frame_count)
        mask_b = _align_temporal_maps(residual_fields["mask_b"].float(), frame_count)
        only_a = ((mask_a > 0.5) & ~(mask_b > 0.5)).float()
        only_b = ((mask_b > 0.5) & ~(mask_a > 0.5)).float()
        unique_a_volume = _align_temporal_maps(residual_fields["unique_a_volume"], frame_count)
        unique_b_volume = _align_temporal_maps(residual_fields["unique_b_volume"], frame_count)
        if residual_fields["compare_mode"] == "resampled":
            warnings.append(
                "temporal predictor mask layouts differed; used resampled residual compare "
                f"on shared grid { _shape_label(residual_fields['common_shape']) }"
            )
        if bool(only_a.any()):
            artifacts.append(
                _render_temporal_mask_overlay(
                    overlay_dir,
                    base_frames,
                    only_a,
                    stem="unique_mask_a",
                    title="Temporal Positions Only In Run A",
                    metadata={
                        "source": "mask_map",
                        "run": "a",
                        "frames": frame_count,
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
        if bool(unique_a_volume.abs().amax() > 0):
            artifacts.extend(
                _render_temporal_scalar_overlay_pair(
                    overlay_dir,
                    base_frames,
                    unique_a_volume,
                    stem="unique_residual_a",
                    overlay_title="Temporal Unique Residual Hotspots In Run A",
                    heatmap_title="Temporal Unique Residual Heatmap In Run A",
                    mode="compare_unique",
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "a",
                        "frames": frame_count,
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
            if residual_fields["compare_mode"] == "resampled":
                unique_rows_a = _top_abs_rows_3d(unique_a_volume, value_key="residual_norm")
                unique_columns_a = ["rank", "frame", "row", "col", "residual_norm"]
            else:
                unique_rows_a = _top_unique_rows_3d(records_a, records_b)
                unique_columns_a = ["rank", "time_index", "frame_start", "frame_end", "row", "col", "token", "residual_norm", "cosine"]
            summaries.append(
                OverlaySummary(
                    name="top_temporal_unique_residual_a",
                    title="Top Temporal Unique Residual Hotspots In Run A",
                    columns=unique_columns_a,
                    rows=unique_rows_a,
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "a",
                        "compare_mode": residual_fields["compare_mode"],
                    },
                )
            )
        if bool(only_b.any()):
            artifacts.append(
                _render_temporal_mask_overlay(
                    overlay_dir,
                    base_frames,
                    only_b,
                    stem="unique_mask_b",
                    title="Temporal Positions Only In Run B",
                    metadata={
                        "source": "mask_map",
                        "run": "b",
                        "frames": frame_count,
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
        if bool(unique_b_volume.abs().amax() > 0):
            artifacts.extend(
                _render_temporal_scalar_overlay_pair(
                    overlay_dir,
                    base_frames,
                    unique_b_volume,
                    stem="unique_residual_b",
                    overlay_title="Temporal Unique Residual Hotspots In Run B",
                    heatmap_title="Temporal Unique Residual Heatmap In Run B",
                    mode="compare_unique",
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "b",
                        "frames": frame_count,
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
            if residual_fields["compare_mode"] == "resampled":
                unique_rows_b = _top_abs_rows_3d(unique_b_volume, value_key="residual_norm")
                unique_columns_b = ["rank", "frame", "row", "col", "residual_norm"]
            else:
                unique_rows_b = _top_unique_rows_3d(records_b, records_a)
                unique_columns_b = ["rank", "time_index", "frame_start", "frame_end", "row", "col", "token", "residual_norm", "cosine"]
            summaries.append(
                OverlaySummary(
                    name="top_temporal_unique_residual_b",
                    title="Top Temporal Unique Residual Hotspots In Run B",
                    columns=unique_columns_b,
                    rows=unique_rows_b,
                    metadata={
                        "source": "residual",
                        "scope": "unique_positions",
                        "run": "b",
                        "compare_mode": residual_fields["compare_mode"],
                    },
                )
            )

        delta_map = _align_temporal_maps(residual_fields["delta_volume"], frame_count)
        if bool(delta_map.abs().amax() > 0):
            artifacts.extend(
                _render_temporal_signed_overlay_pair(
                    overlay_dir,
                    base_frames,
                    delta_map,
                    stem="residual_delta",
                    overlay_title="Temporal Residual Delta Overlay",
                    heatmap_title="Temporal Residual Delta Heatmap",
                    mode="compare_delta",
                    metadata={
                        "source": "residual",
                        "delta": "b_minus_a",
                        "scope": "matched_positions",
                        "frames": frame_count,
                        "compare_mode": residual_fields["compare_mode"],
                        "common_grid": _shape_label(residual_fields["common_shape"]),
                    },
                )
            )
            summaries.append(
                OverlaySummary(
                    name="top_temporal_residual_deltas",
                    title="Top Temporal Residual Deltas",
                    columns=["rank", "frame", "row", "col", "delta"],
                    rows=_top_abs_rows_3d(delta_map, value_key="delta"),
                    metadata={
                        "source": "residual",
                        "delta": "b_minus_a",
                        "scope": "matched_positions",
                        "compare_mode": residual_fields["compare_mode"],
                    },
                )
            )
    else:
        warnings.append("mask_map tensors are unavailable; temporal mask compare overlays skipped")

    return artifacts, summaries, warnings


def _repr_compare_overlays_image(
    overlay_dir: Path,
    sample_tensor,
    bundle_a: RunBundle,
    bundle_b: RunBundle,
) -> tuple[list[OverlayArtifact], list[OverlaySummary], list[str]]:
    artifacts: list[OverlayArtifact] = []
    summaries: list[OverlaySummary] = []
    warnings: list[str] = []
    base_rgb = _tensor_to_rgb_array(sample_tensor[0])

    context_pair = _tensor_pair(bundle_a, bundle_b, "context")
    if context_pair is not None and context_pair[0].ndim >= 3 and context_pair[1].ndim >= 3:
        delta_map = _patch_delta_map_from_context(context_pair[0], context_pair[1])
        delta_variant = "b_minus_a_norm"
        if delta_map is not None:
            pass
        else:
            delta_map = _resampled_patch_delta_map(context_pair[0], context_pair[1])
            delta_variant = "resampled_patch_norm_delta"
            if delta_map is not None:
                warnings.append("context token layouts differed; used resampled patch-norm compare")
        if delta_map is not None:
            artifacts.extend(
                _render_signed_overlay_pair(
                    overlay_dir,
                    base_rgb,
                    delta_map,
                    stem="context_delta",
                    overlay_title="Patch Token Delta Overlay",
                    heatmap_title="Patch Token Delta Heatmap",
                    mode="compare_delta",
                    metadata={"source": "context", "delta": delta_variant},
                )
            )
            summaries.append(
                OverlaySummary(
                    name="top_context_deltas",
                    title="Top Patch Token Deltas",
                    columns=["rank", "row", "col", "delta"],
                    rows=_top_abs_rows_2d(delta_map, value_key="delta"),
                    metadata={"source": "context", "delta": delta_variant},
                )
            )
        else:
            warnings.append("context tokens could not be reshaped into a square patch grid")
    else:
        warnings.append("context tensors differ or are unavailable; patch token delta overlay skipped")

    layer_tokens_pair = _tensor_pair(bundle_a, bundle_b, "layer_tokens")
    if layer_tokens_pair is not None and layer_tokens_pair[0].ndim >= 4 and layer_tokens_pair[1].ndim >= 4:
        layer_delta_maps = []
        layer_labels = []
        layer_pairs = _shared_layer_pairs(
            bundle_a,
            bundle_b,
            count_a=int(layer_tokens_pair[0].shape[0]),
            count_b=int(layer_tokens_pair[1].shape[0]),
        )
        if not layer_pairs:
            warnings.append("layer indices did not overlap; layer-wise token deltas skipped")
        elif (
            len(layer_pairs) != int(layer_tokens_pair[0].shape[0])
            or len(layer_pairs) != int(layer_tokens_pair[1].shape[0])
        ):
            warnings.append("layer sets differed; layer-wise image compare used shared layer ids only")
        used_resampled_layer_compare = False
        for layer_index_a, layer_index_b, layer_id in layer_pairs:
            layer_delta_map = _patch_delta_map_from_context(
                layer_tokens_pair[0][layer_index_a],
                layer_tokens_pair[1][layer_index_b],
            )
            if layer_delta_map is None:
                layer_delta_map = _resampled_patch_delta_map(
                    layer_tokens_pair[0][layer_index_a],
                    layer_tokens_pair[1][layer_index_b],
                )
                if layer_delta_map is None:
                    layer_delta_maps = []
                    warnings.append("layer_tokens could not be reshaped into a square patch grid; layer-wise token deltas skipped")
                    break
                used_resampled_layer_compare = True
            layer_delta_maps.append(layer_delta_map)
            layer_labels.append(str(layer_id))
        if layer_delta_maps:
            if used_resampled_layer_compare:
                warnings.append("layer-wise token layouts differed; used resampled patch-norm compare")
            artifacts.extend(
                _render_signed_labeled_contact_sheet(
                    overlay_dir,
                    base_rgb,
                    layer_delta_maps,
                    stem="layer_token_delta_layers",
                    overlay_title="Layer-Wise Patch Token Delta Overlays",
                    heatmap_title="Layer-Wise Patch Token Delta Heatmaps",
                    mode="compare_delta_layers",
                    metadata={"source": "layer_tokens", "delta": "b_minus_a_norm", "layer_count": len(layer_delta_maps)},
                    labels=[f"Layer {label}" for label in layer_labels],
                )
            )
            summaries.append(
                OverlaySummary(
                    name="layer_token_delta_progression",
                    title="Layer Token Delta Progression",
                    columns=[
                        "layer",
                        "peak_row",
                        "peak_col",
                        "peak_delta",
                        "peak_abs_delta",
                        "mean_abs_delta",
                        "mean_signed_delta",
                        "mean_abs_delta_from_prev",
                    ],
                    rows=_signed_progression_rows_2d(layer_delta_maps, labels=layer_labels),
                    metadata={"source": "layer_tokens", "delta": "b_minus_a_norm"},
                )
            )
    else:
        warnings.append("layer_tokens tensors differ or are unavailable; layer-wise token delta overlays skipped")

    attention_pair = _same_tensor_pair(bundle_a, bundle_b, "attention")
    if attention_pair is not None and attention_pair[0].ndim == 5:
        cls_delta = _extract_cls_attention_map(attention_pair[1]) - _extract_cls_attention_map(attention_pair[0])
        artifacts.extend(
            _render_signed_overlay_pair(
                overlay_dir,
                base_rgb,
                cls_delta,
                stem="attention_delta",
                overlay_title="CLS Attention Delta Overlay",
                heatmap_title="CLS Attention Delta Heatmap",
                mode="compare_delta",
                metadata={"source": "attention", "variant": "last_layer_cls_mean", "delta": "b_minus_a"},
            )
        )
        summaries.append(
            OverlaySummary(
                name="top_attention_deltas",
                title="Top CLS Attention Deltas",
                columns=["rank", "row", "col", "delta"],
                rows=_top_abs_rows_2d(cls_delta, value_key="delta"),
                metadata={"source": "attention", "variant": "last_layer_cls_mean", "delta": "b_minus_a"},
            )
        )

        rollout_delta = _extract_attention_rollout_map(attention_pair[1]) - _extract_attention_rollout_map(attention_pair[0])
        artifacts.extend(
            _render_signed_overlay_pair(
                overlay_dir,
                base_rgb,
                rollout_delta,
                stem="attention_rollout_delta",
                overlay_title="Attention Rollout Delta Overlay",
                heatmap_title="Attention Rollout Delta Heatmap",
                mode="compare_delta",
                metadata={"source": "attention", "variant": "rollout", "delta": "b_minus_a"},
            )
        )
        summaries.append(
            OverlaySummary(
                name="top_attention_rollout_deltas",
                title="Top Attention Rollout Deltas",
                columns=["rank", "row", "col", "delta"],
                rows=_top_abs_rows_2d(rollout_delta, value_key="delta"),
                metadata={"source": "attention", "variant": "rollout", "delta": "b_minus_a"},
            )
        )

        cls_layer_deltas = [
            map_b - map_a
            for map_a, map_b in zip(
                _extract_cls_attention_layer_maps(attention_pair[0]),
                _extract_cls_attention_layer_maps(attention_pair[1]),
            )
        ]
        artifacts.extend(
            _render_signed_labeled_contact_sheet(
                overlay_dir,
                base_rgb,
                cls_layer_deltas,
                stem="attention_delta_layers",
                overlay_title="Layer-Wise CLS Attention Delta Overlays",
                heatmap_title="Layer-Wise CLS Attention Delta Heatmaps",
                mode="compare_delta_layers",
                metadata={"source": "attention", "variant": "layer_cls_mean", "delta": "b_minus_a", "layer_count": len(cls_layer_deltas)},
            )
        )
        summaries.append(
            OverlaySummary(
                name="attention_delta_progression",
                title="CLS Attention Delta Progression",
                columns=[
                    "layer",
                    "peak_row",
                    "peak_col",
                    "peak_delta",
                    "peak_abs_delta",
                    "mean_abs_delta",
                    "mean_signed_delta",
                    "mean_abs_delta_from_prev",
                ],
                rows=_signed_progression_rows_2d(cls_layer_deltas),
                metadata={"source": "attention", "variant": "layer_cls_mean", "delta": "b_minus_a"},
            )
        )

        rollout_layer_deltas = [
            map_b - map_a
            for map_a, map_b in zip(
                _extract_attention_rollout_layer_maps(attention_pair[0]),
                _extract_attention_rollout_layer_maps(attention_pair[1]),
            )
        ]
        artifacts.extend(
            _render_signed_labeled_contact_sheet(
                overlay_dir,
                base_rgb,
                rollout_layer_deltas,
                stem="attention_rollout_delta_layers",
                overlay_title="Layer-Wise Attention Rollout Delta Overlays",
                heatmap_title="Layer-Wise Attention Rollout Delta Heatmaps",
                mode="compare_delta_layers",
                metadata={"source": "attention", "variant": "rollout_progression", "delta": "b_minus_a", "layer_count": len(rollout_layer_deltas)},
            )
        )
        summaries.append(
            OverlaySummary(
                name="attention_rollout_delta_progression",
                title="Attention Rollout Delta Progression",
                columns=[
                    "layer",
                    "peak_row",
                    "peak_col",
                    "peak_delta",
                    "peak_abs_delta",
                    "mean_abs_delta",
                    "mean_signed_delta",
                    "mean_abs_delta_from_prev",
                ],
                rows=_signed_progression_rows_2d(rollout_layer_deltas),
                metadata={"source": "attention", "variant": "rollout_progression", "delta": "b_minus_a"},
            )
        )
    else:
        warnings.append("attention tensors differ or are unavailable; attention delta overlays skipped")

    return artifacts, summaries, warnings


def _repr_compare_overlays_video(
    overlay_dir: Path,
    sample_tensor,
    bundle_a: RunBundle,
    bundle_b: RunBundle,
) -> tuple[list[OverlayArtifact], list[OverlaySummary], list[str]]:
    artifacts: list[OverlayArtifact] = []
    summaries: list[OverlaySummary] = []
    warnings: list[str] = []
    frames = sample_tensor[0]
    base_frames = [_tensor_to_rgb_array(frame) for frame in frames]
    frame_count = len(base_frames)
    mean_base_rgb = _mean_frame_rgb(base_frames)

    context_pair = _tensor_pair(bundle_a, bundle_b, "context")
    if context_pair is not None and context_pair[0].ndim >= 3 and context_pair[1].ndim >= 3:
        delta_volume = _token_delta_volume_from_sequence(context_pair[0], context_pair[1], bundle_a)
        delta_variant = "b_minus_a_norm"
        if delta_volume is not None:
            pass
        else:
            delta_volume = _resampled_token_delta_volume(context_pair[0], bundle_a, context_pair[1], bundle_b)
            delta_variant = "resampled_token_norm_delta"
            if delta_volume is not None:
                warnings.append("context token layouts differed; used resampled temporal token-norm compare")
        if delta_volume is not None:
            aligned_delta = _align_temporal_maps(delta_volume, frame_count)
            artifacts.extend(
                _render_temporal_scalar_overlay_pair(
                    overlay_dir,
                    base_frames,
                    aligned_delta,
                    stem="context_delta",
                    overlay_title="Temporal Patch Token Delta Overlay",
                    heatmap_title="Temporal Patch Token Delta Heatmap",
                    mode="compare_delta",
                    metadata={"source": "context", "delta": delta_variant, "frames": frame_count},
                )
            )
            summaries.append(
                OverlaySummary(
                    name="top_temporal_context_deltas",
                    title="Top Temporal Patch Token Deltas",
                    columns=["rank", "frame", "row", "col", "delta"],
                    rows=_top_abs_rows_3d(aligned_delta, value_key="delta"),
                    metadata={"source": "context", "delta": delta_variant},
                )
            )
            summaries.append(
                OverlaySummary(
                    name="temporal_context_delta_profile",
                    title="Temporal Context Delta Profile",
                    columns=["frame", "peak_row", "peak_col", "peak_delta", "peak_abs_delta", "mean_delta", "mean_abs_delta"],
                    rows=_frame_profile_rows_3d(aligned_delta),
                    metadata={"source": "context", "delta": delta_variant, "profile": "framewise"},
                )
            )
        else:
            warnings.append("context tokens could not be reshaped into a stable video token grid")
    else:
        warnings.append("context tensors differ or are unavailable; temporal token delta overlay skipped")

    layer_tokens_pair = _tensor_pair(bundle_a, bundle_b, "layer_tokens")
    if layer_tokens_pair is not None and layer_tokens_pair[0].ndim >= 4 and layer_tokens_pair[1].ndim >= 4:
        layer_delta_volumes = []
        layer_labels = []
        layer_pairs = _shared_layer_pairs(
            bundle_a,
            bundle_b,
            count_a=int(layer_tokens_pair[0].shape[0]),
            count_b=int(layer_tokens_pair[1].shape[0]),
        )
        if not layer_pairs:
            warnings.append("layer indices did not overlap; layer-wise temporal deltas skipped")
        elif (
            len(layer_pairs) != int(layer_tokens_pair[0].shape[0])
            or len(layer_pairs) != int(layer_tokens_pair[1].shape[0])
        ):
            warnings.append("layer sets differed; layer-wise video compare used shared layer ids only")
        used_resampled_layer_compare = False
        for layer_index_a, layer_index_b, layer_id in layer_pairs:
            delta_volume = _token_delta_volume_from_sequence(
                layer_tokens_pair[0][layer_index_a],
                layer_tokens_pair[1][layer_index_b],
                bundle_a,
            )
            if delta_volume is None:
                delta_volume = _resampled_token_delta_volume(
                    layer_tokens_pair[0][layer_index_a],
                    bundle_a,
                    layer_tokens_pair[1][layer_index_b],
                    bundle_b,
                )
                if delta_volume is None:
                    layer_delta_volumes = []
                    warnings.append("layer_tokens could not be reshaped into a stable video token grid; layer-wise temporal deltas skipped")
                    break
                used_resampled_layer_compare = True
            layer_delta_volumes.append(delta_volume)
            layer_labels.append(str(layer_id))
        if layer_delta_volumes:
            if used_resampled_layer_compare:
                warnings.append("layer-wise token layouts differed; used resampled temporal token-norm compare")
            layer_mean_maps = [volume.mean(dim=0) for volume in layer_delta_volumes]
            artifacts.extend(
                _render_scalar_labeled_contact_sheet(
                    overlay_dir,
                    mean_base_rgb,
                    layer_mean_maps,
                    stem="layer_token_delta_layers",
                    overlay_title="Layer-Wise Temporal Token Delta Overlays",
                    heatmap_title="Layer-Wise Temporal Token Delta Heatmaps",
                    mode="compare_delta_layers",
                    metadata={"source": "layer_tokens", "delta": "b_minus_a_norm", "layer_count": len(layer_mean_maps)},
                    labels=[f"Layer {label}" for label in layer_labels],
                )
            )
            summaries.append(
                OverlaySummary(
                    name="layer_token_temporal_delta_progression",
                    title="Layer-Wise Temporal Token Delta Progression",
                    columns=[
                        "layer",
                        "peak_frame",
                        "peak_row",
                        "peak_col",
                        "peak_delta",
                        "peak_abs_delta",
                        "mean_delta",
                        "mean_abs_delta",
                        "mean_abs_delta_from_prev",
                    ],
                    rows=_scalar_progression_rows_3d(layer_delta_volumes, labels=layer_labels),
                    metadata={"source": "layer_tokens", "delta": "b_minus_a_norm"},
                )
            )
    else:
        warnings.append("layer_tokens tensors differ or are unavailable; layer-wise temporal token deltas skipped")

    return artifacts, summaries, warnings


def _build_compare_overlay_manifest(
    run_dir: Path,
    *,
    suite: str,
    bundle_a: RunBundle,
    bundle_b: RunBundle,
    input_kind: str | None,
    records_a: dict[Any, dict[str, Any]] | None = None,
    records_b: dict[Any, dict[str, Any]] | None = None,
) -> tuple[Path | None, dict[str, Any], list[str]]:
    warnings: list[str] = []
    sample_path = _normalized_sample_path(bundle_a)
    if sample_path is None or sample_path != _normalized_sample_path(bundle_b):
        warnings.append("sample_path differs between runs; compare overlays are skipped")
        return None, {}, warnings

    render_config = _common_compare_render_config(bundle_a, bundle_b)
    config_a = bundle_a.metadata.get("adapter_config", {})
    config_b = bundle_b.metadata.get("adapter_config", {})
    if config_a.get("image_size") != config_b.get("image_size") or config_a.get("num_frames") != config_b.get("num_frames"):
        warnings.append(
            "mixed-resolution or mixed-frame compare used a common render config "
            f"(image_size={render_config['image_size']}, num_frames={render_config['num_frames']})"
        )
    image_size = render_config["image_size"]
    num_frames = render_config["num_frames"]
    try:
        sample_tensor = load_sample_tensor(Path(sample_path), image_size=image_size, num_frames=num_frames)
    except Exception as exc:
        warnings.append(f"failed to load sample for compare overlays: {exc}")
        return None, {}, warnings

    overlay_dir = ensure_dir(run_dir / "overlays")
    artifacts: list[OverlayArtifact] = []
    summaries: list[OverlaySummary] = []
    sample_input_kind = "image" if sample_tensor.ndim == 4 else "video" if sample_tensor.ndim == 5 else "unknown"

    if suite == "predictor":
        if input_kind == "image" and isinstance(records_a, dict) and isinstance(records_b, dict):
            generated_artifacts, generated_summaries, overlay_warnings = _predictor_compare_overlays_2d(
                overlay_dir,
                sample_tensor,
                bundle_a,
                bundle_b,
                records_a,
                records_b,
            )
        elif input_kind == "video" and isinstance(records_a, dict) and isinstance(records_b, dict):
            generated_artifacts, generated_summaries, overlay_warnings = _predictor_compare_overlays_3d(
                overlay_dir,
                sample_tensor,
                bundle_a,
                bundle_b,
                records_a,
                records_b,
            )
        else:
            generated_artifacts, generated_summaries = [], []
            overlay_warnings = ["predictor compare overlays require matched image/video predictor runs"]
        artifacts.extend(generated_artifacts)
        summaries.extend(generated_summaries)
        warnings.extend(overlay_warnings)
    elif suite == "repr":
        if sample_tensor.ndim == 4:
            generated_artifacts, generated_summaries, overlay_warnings = _repr_compare_overlays_image(
                overlay_dir,
                sample_tensor,
                bundle_a,
                bundle_b,
            )
            artifacts.extend(generated_artifacts)
            summaries.extend(generated_summaries)
            warnings.extend(overlay_warnings)
        elif sample_tensor.ndim == 5:
            generated_artifacts, generated_summaries, overlay_warnings = _repr_compare_overlays_video(
                overlay_dir,
                sample_tensor,
                bundle_a,
                bundle_b,
            )
            artifacts.extend(generated_artifacts)
            summaries.extend(generated_summaries)
            warnings.extend(overlay_warnings)
        else:
            warnings.append("repr compare overlays are only implemented for image/video tensor inputs")
    else:
        warnings.append(f"{suite} compare overlays are not implemented")

    if not artifacts and not summaries:
        return None, {}, warnings

    manifest = {
        "status": "ok",
        "suite": suite,
        "input_kind": sample_input_kind,
        "sample_path": sample_path,
        "render_config": render_config,
        "artifacts": [asdict(artifact) for artifact in artifacts],
        "summaries": [asdict(summary) for summary in summaries],
    }
    manifest_path = overlay_dir / "manifest.json"
    write_json(manifest_path, manifest)
    return manifest_path, manifest, warnings


def _render_compare_report(run_dir: Path, payload: dict[str, Any]) -> Path:
    manifest = payload["manifest"]
    metadata = payload["metadata"]
    tables_payload = payload.get("tables", {})
    overlay_manifest = payload.get("overlay_manifest", {})
    metrics_rows = tables_payload.get("shared_metric_rows", [])
    matched_rows = tables_payload.get("matched_residual_rows", [])
    unique_a_rows = tables_payload.get("unique_a_rows", [])
    unique_b_rows = tables_payload.get("unique_b_rows", [])
    predictor_compare_rows = tables_payload.get("predictor_compare_rows", [])
    predictor_temporal_band_rows = tables_payload.get("predictor_temporal_band_rows", [])
    vjepa_layout_rows = tables_payload.get("vjepa_layout_rows", [])
    vjepa_normalized_metric_rows = tables_payload.get("vjepa_normalized_metric_rows", [])
    vjepa_temporal_band_rows = tables_payload.get("vjepa_temporal_band_rows", [])
    vjepa_shared_layer_rows = tables_payload.get("vjepa_shared_layer_rows", [])
    vjepa_shared_layer_band_rows = tables_payload.get("vjepa_shared_layer_band_rows", [])
    warnings = metadata.get("warnings", [])
    publication_figure = ensure_compare_publication_figure(
        run_dir,
        manifest=manifest,
        metadata=metadata,
        tables_payload=tables_payload,
        overlay_manifest=overlay_manifest,
    )

    metrics_columns = ["metric", "value_a", "value_b", "delta_b_minus_a", "relative_b_minus_a"]
    matched_columns = [
        column
        for column in (
            "time_index",
            "frame_start",
            "frame_end",
            "row",
            "col",
            "token_a",
            "token_b",
            "residual_a",
            "residual_b",
            "residual_delta_b_minus_a",
            "cosine_a",
            "cosine_b",
            "cosine_delta_b_minus_a",
        )
        if matched_rows and column in matched_rows[0]
    ]
    unique_columns = [
        column
        for column in ("time_index", "frame_start", "frame_end", "row", "col", "token", "residual_norm", "cosine", "pred_norm", "target_norm")
        if (unique_a_rows and column in unique_a_rows[0]) or (unique_b_rows and column in unique_b_rows[0])
    ]
    predictor_compare_columns = [
        column
        for column in (
            "compare_mode",
            "grid_a",
            "grid_b",
            "common_grid",
            "matched_support",
            "union_support",
            "overlap_fraction",
            "only_a_support",
            "only_b_support",
            "mean_abs_residual_delta",
            "max_abs_residual_delta",
            "uncertainty_compare_mode",
            "mean_abs_uncertainty_delta",
            "max_abs_uncertainty_delta",
        )
        if predictor_compare_rows and column in predictor_compare_rows[0]
    ]
    predictor_temporal_band_columns = [
        column
        for column in (
            "compare_mode",
            "band",
            "frame_start",
            "frame_end",
            "peak_frame",
            "peak_row",
            "peak_col",
            "peak_delta",
            "peak_abs_delta",
            "mean_delta",
            "mean_abs_delta",
        )
        if predictor_temporal_band_rows and column in predictor_temporal_band_rows[0]
    ]
    status_rows = [{key: value for key, value in metadata.items() if key != "warnings"}]
    status_columns = [key for key in metadata if key != "warnings"]
    vjepa_layout_columns = [
        column
        for column in (
            "run",
            "model",
            "image_size",
            "frame_count",
            "patch_grid",
            "time_tokens",
            "total_tokens",
            "visible_tokens",
            "visible_fraction",
            "tokens_per_frame",
            "effective_rank",
            "effective_rank_per_1k_tokens",
            "anisotropy",
            "first_last_linear_cka",
        )
        if vjepa_layout_rows and column in vjepa_layout_rows[0]
    ]
    vjepa_shared_layer_columns = [
        column
        for column in (
            "layer",
            "compare_mode",
            "peak_frame",
            "peak_row",
            "peak_col",
            "peak_delta",
            "peak_abs_delta",
            "mean_delta",
            "mean_abs_delta",
            "mean_abs_delta_from_prev",
        )
        if vjepa_shared_layer_rows and column in vjepa_shared_layer_rows[0]
    ]
    vjepa_temporal_band_columns = [
        column
        for column in (
            "compare_mode",
            "band",
            "frame_start",
            "frame_end",
            "peak_frame",
            "peak_row",
            "peak_col",
            "peak_delta",
            "peak_abs_delta",
            "mean_delta",
            "mean_abs_delta",
        )
        if vjepa_temporal_band_rows and column in vjepa_temporal_band_rows[0]
    ]
    vjepa_shared_layer_band_columns = [
        column
        for column in (
            "layer",
            "compare_mode",
            "band",
            "frame_start",
            "frame_end",
            "peak_frame",
            "peak_row",
            "peak_col",
            "peak_delta",
            "peak_abs_delta",
            "mean_delta",
            "mean_abs_delta",
        )
        if vjepa_shared_layer_band_rows and column in vjepa_shared_layer_band_rows[0]
    ]

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>JEPA-Dynamics Compare Report</title>
  <style>
    body {{ font-family: Georgia, 'Times New Roman', serif; margin: 40px; color: #182028; }}
    h1, h2, h3 {{ margin-bottom: 8px; }}
    p {{ max-width: 80ch; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #cfd8dc; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f6f8fa; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
    .card {{ border: 1px solid #d7dee2; padding: 16px; background: #fbfcfd; }}
    .overlay-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; }}
    .overlay-card {{ margin: 0; border: 1px solid #d7dee2; background: #fbfcfd; padding: 12px; }}
    .overlay-card img {{ width: 100%; height: auto; display: block; border: 1px solid #e2e8ec; }}
    .overlay-card figcaption {{ margin-top: 8px; font-size: 14px; }}
    code {{ background: #f0f3f5; padding: 1px 4px; }}
    a {{ color: #0f5c78; text-decoration: none; }}
    ul {{ padding-left: 20px; }}
  </style>
</head>
<body>
  <h1>JEPA-Dynamics Compare Report</h1>
  <p>
    Comparing <code>{escape(str(manifest["model_a"]))}</code> against
    <code>{escape(str(manifest["model_b"]))}</code> for suite
    <code>{escape(str(manifest["suite"]))}</code>.
  </p>
  <div class="grid">
    <section class="card">
      <h2>Run A</h2>
      <p><code>{escape(str(manifest["run_a"]))}</code></p>
      {(
          f'<p><a href="{escape(_relative_link(run_dir, Path(manifest["run_a"]) / "report.html"))}">Open source report</a></p>'
      ) if manifest.get("run_a") and (Path(manifest["run_a"]) / "report.html").exists() else ""}
    </section>
    <section class="card">
      <h2>Run B</h2>
      <p><code>{escape(str(manifest["run_b"]))}</code></p>
      {(
          f'<p><a href="{escape(_relative_link(run_dir, Path(manifest["run_b"]) / "report.html"))}">Open source report</a></p>'
      ) if manifest.get("run_b") and (Path(manifest["run_b"]) / "report.html").exists() else ""}
    </section>
  </div>
  <section>
    <h2>Comparison Status</h2>
    {_render_table(status_rows, status_columns)}
  </section>
  {(
      "<section><h2>Warnings</h2><ul>"
      + "".join(f"<li>{escape(str(item))}</li>" for item in warnings)
      + "</ul></section>"
  ) if warnings else ""}
  <section>
    <h2>Shared Metric Deltas</h2>
    {_render_table(metrics_rows, metrics_columns)}
  </section>
  {(
      "<section><h2>Predictor Grid Summary</h2>"
      + _render_table(predictor_compare_rows, predictor_compare_columns)
      + "</section>"
  ) if predictor_compare_rows else ""}
  {(
      "<section><h2>Predictor Temporal Band Summary</h2>"
      + _render_table(predictor_temporal_band_rows, predictor_temporal_band_columns)
      + "</section>"
  ) if predictor_temporal_band_rows else ""}
  {(
      "<section><h2>V-JEPA Layout Summary</h2>"
      + _render_table(vjepa_layout_rows, vjepa_layout_columns)
      + "</section>"
  ) if vjepa_layout_rows else ""}
  {(
      "<section><h2>V-JEPA Normalized Metric Deltas</h2>"
      + _render_table(vjepa_normalized_metric_rows, metrics_columns)
      + "</section>"
  ) if vjepa_normalized_metric_rows else ""}
  {(
      "<section><h2>V-JEPA Temporal Band Summary</h2>"
      + _render_table(vjepa_temporal_band_rows, vjepa_temporal_band_columns)
      + "</section>"
  ) if vjepa_temporal_band_rows else ""}
  {(
      "<section><h2>V-JEPA Shared Layer Delta Summary</h2>"
      + _render_table(vjepa_shared_layer_rows, vjepa_shared_layer_columns)
      + "</section>"
  ) if vjepa_shared_layer_rows else ""}
  {(
      "<section><h2>V-JEPA Shared Layer Band Summary</h2>"
      + _render_table(vjepa_shared_layer_band_rows, vjepa_shared_layer_band_columns)
      + "</section>"
  ) if vjepa_shared_layer_band_rows else ""}
  {(
      "<section><h2>Publication Figure</h2>"
      f"<figure class=\"overlay-card\"><img src=\"{escape(_relative_link(run_dir, publication_figure))}\" alt=\"Publication Compare Figure\"></figure>"
      "</section>"
  ) if publication_figure is not None else ""}
  {(
      "<section><h2>Compare Overlays</h2>"
      f"<div class=\"overlay-grid\">{_render_overlay_cards(run_dir, overlay_manifest)}</div>"
      "</section>"
  ) if overlay_manifest.get("artifacts") else ""}
  {(
      "<section><h2>Compare Overlay Summaries</h2>"
      f"{_render_summary_tables(overlay_manifest)}"
      "</section>"
  ) if overlay_manifest.get("summaries") else ""}
  {(
      "<section><h2>Matched Residual Deltas</h2>"
      + _render_table(matched_rows, matched_columns)
      + "</section>"
  ) if matched_rows else ""}
  {(
      "<section><h2>Unique Hotspots In Run A</h2>"
      + _render_table(unique_a_rows, unique_columns)
      + "</section>"
  ) if unique_a_rows else ""}
  {(
      "<section><h2>Unique Hotspots In Run B</h2>"
      + _render_table(unique_b_rows, unique_columns)
      + "</section>"
  ) if unique_b_rows else ""}
</body>
</html>
"""
    report_path = run_dir / "report.html"
    write_text(report_path, html)
    return report_path


def run_compare(args: Namespace) -> RunnerResult:
    run_dir = make_run_dir(args.output_dir, f"{args.model_a}_vs_{args.model_b}_{args.suite}")
    manifest = {
        "command": "compare",
        "suite": args.suite,
        "model_a": args.model_a,
        "model_b": args.model_b,
        "run_a": str(args.run_a) if args.run_a else None,
        "run_b": str(args.run_b) if args.run_b else None,
    }
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)
    artifacts = [RunArtifact(kind="manifest", path=manifest_path)]

    if args.run_a is None or args.run_b is None:
        metadata = {"status": "blocked", "error": "compare requires both --run-a and --run-b"}
        metadata_path = run_dir / "metadata.json"
        write_json(metadata_path, metadata)
        report_path = _render_compare_report(run_dir, {"manifest": manifest, "metadata": metadata, "tables": {}, "overlay_manifest": {}})
        artifacts.extend([RunArtifact(kind="metadata", path=metadata_path), RunArtifact(kind="report", path=report_path)])
        return RunnerResult(
            command="compare",
            summary=f"Prepared compare run at {run_dir}, but execution is blocked",
            artifacts=artifacts,
            metadata=manifest | metadata,
        )

    bundle_a = _load_run_bundle(Path(args.run_a))
    bundle_b = _load_run_bundle(Path(args.run_b))
    warnings: list[str] = []
    if bundle_a.metadata.get("status") != "ok":
        warnings.append(f"run A status is {bundle_a.metadata.get('status')}")
    if bundle_b.metadata.get("status") != "ok":
        warnings.append(f"run B status is {bundle_b.metadata.get('status')}")
    if bundle_a.manifest.get("analysis") != args.suite:
        warnings.append(f"run A analysis is {bundle_a.manifest.get('analysis')}, expected {args.suite}")
    if bundle_b.manifest.get("analysis") != args.suite:
        warnings.append(f"run B analysis is {bundle_b.manifest.get('analysis')}, expected {args.suite}")

    shared_metric_rows = _shared_metric_rows(bundle_a, bundle_b)
    tables: dict[str, Any] = {"shared_metric_rows": shared_metric_rows}
    summary_metrics: dict[str, Any] = {
        "shared_metric_count": len(shared_metric_rows),
    }

    if (
        args.suite == "repr"
        and _is_vjepa2_family_model(args.model_a)
        and _is_vjepa2_family_model(args.model_b)
    ):
        vjepa_tables, vjepa_summary_metrics = _vjepa_repr_compare_tables(bundle_a, bundle_b)
        tables.update(vjepa_tables)
        summary_metrics.update({key: value for key, value in vjepa_summary_metrics.items() if value is not None})

    input_kind_a = None
    input_kind_b = None
    records_a: dict[Any, dict[str, Any]] | None = None
    records_b: dict[Any, dict[str, Any]] | None = None
    if args.suite == "predictor":
        input_kind_a, records_a = _predictor_position_records(bundle_a)
        input_kind_b, records_b = _predictor_position_records(bundle_b)
        same_sample = _normalized_sample_path(bundle_a) == _normalized_sample_path(bundle_b)
        same_input_kind = input_kind_a == input_kind_b and input_kind_a is not None
        predictor_compare_rows: list[dict[str, Any]] = []
        predictor_temporal_band_rows: list[dict[str, Any]] = []
        predictor_summary_metrics: dict[str, Any] = {}
        if not same_sample:
            warnings.append("sample_path differs between runs; positional comparison is skipped")
        if not same_input_kind:
            warnings.append("input kind differs between runs; positional comparison is skipped")
        if same_sample and same_input_kind:
            matched_rows, unique_a_rows, unique_b_rows = _compare_position_records(records_a, records_b)
            tables["matched_residual_rows"] = matched_rows
            tables["unique_a_rows"] = unique_a_rows
            tables["unique_b_rows"] = unique_b_rows
            if input_kind_a == "image":
                predictor_compare_rows, predictor_summary_metrics = _predictor_compare_summary_rows_2d(
                    bundle_a,
                    bundle_b,
                    records_a,
                    records_b,
                )
            elif input_kind_a == "video":
                predictor_compare_rows, predictor_temporal_band_rows, predictor_summary_metrics = _predictor_compare_summary_rows_3d(
                    bundle_a,
                    bundle_b,
                    records_a,
                    records_b,
                )
            if predictor_compare_rows:
                tables["predictor_compare_rows"] = predictor_compare_rows
                summary_metrics.update({key: value for key, value in predictor_summary_metrics.items() if value is not None})
                predictor_compare_mode = predictor_compare_rows[0].get("compare_mode")
                if predictor_compare_mode == "resampled":
                    warnings.append("predictor compare used resampled shared-grid fallback for mixed layouts")
            if predictor_temporal_band_rows:
                tables["predictor_temporal_band_rows"] = predictor_temporal_band_rows
            unique_keys_a = set(records_a) - set(records_b)
            unique_keys_b = set(records_b) - set(records_a)
            summary_metrics.update(
                {
                    "matched_position_count": len(set(records_a) & set(records_b)),
                    "unique_a_position_count": len(unique_keys_a),
                    "unique_b_position_count": len(unique_keys_b),
                }
            )
            if matched_rows:
                summary_metrics["max_abs_residual_delta"] = max(abs(row["residual_delta_b_minus_a"]) for row in matched_rows)
                summary_metrics["mean_abs_residual_delta"] = sum(abs(row["residual_delta_b_minus_a"]) for row in matched_rows) / len(matched_rows)
            if unique_keys_a:
                unique_values_a = [float(records_a[key]["residual_norm"]) for key in unique_keys_a]
                summary_metrics["max_unique_a_residual"] = max(unique_values_a)
                summary_metrics["mean_unique_a_residual"] = sum(unique_values_a) / len(unique_values_a)
            if unique_keys_b:
                unique_values_b = [float(records_b[key]["residual_norm"]) for key in unique_keys_b]
                summary_metrics["max_unique_b_residual"] = max(unique_values_b)
                summary_metrics["mean_unique_b_residual"] = sum(unique_values_b) / len(unique_values_b)
    elif args.suite == "training":
        warnings.append("training compare is not implemented yet; only shared metrics are compared")
    else:
        input_kind_a = "repr"
        input_kind_b = "repr"

    overlay_manifest_path = None
    overlay_manifest: dict[str, Any] = {}
    if args.suite in {"predictor", "repr"}:
        overlay_manifest_path, overlay_manifest, overlay_warnings = _build_compare_overlay_manifest(
            run_dir,
            suite=args.suite,
            bundle_a=bundle_a,
            bundle_b=bundle_b,
            input_kind=input_kind_a if input_kind_a == input_kind_b else None,
            records_a=records_a,
            records_b=records_b,
        )
        warnings.extend(overlay_warnings)

    metadata = {
        "status": "ok",
        "input_kind_a": input_kind_a,
        "input_kind_b": input_kind_b,
        "same_sample_path": _normalized_sample_path(bundle_a) == _normalized_sample_path(bundle_b),
        "predictor_compare_mode": tables.get("predictor_compare_rows", [{}])[0].get("compare_mode") if tables.get("predictor_compare_rows") else None,
        "warnings": warnings,
    }
    if overlay_manifest_path is not None:
        metadata["overlay_manifest"] = str(overlay_manifest_path)

    metadata_path = run_dir / "metadata.json"
    metrics_path = run_dir / "metrics.json"
    tables_path = run_dir / "tables.json"
    write_json(metadata_path, _to_jsonable(metadata))
    write_json(metrics_path, _to_jsonable(summary_metrics))
    write_json(tables_path, _to_jsonable(tables))
    report_path = _render_compare_report(
        run_dir,
        {
            "manifest": manifest,
            "metadata": metadata,
            "tables": tables,
            "overlay_manifest": overlay_manifest,
        },
    )
    artifacts.extend(
        [
            RunArtifact(kind="metadata", path=metadata_path),
            RunArtifact(kind="metrics", path=metrics_path),
            RunArtifact(kind="tables", path=tables_path),
            RunArtifact(kind="report", path=report_path),
        ]
    )
    if overlay_manifest_path is not None:
        artifacts.append(RunArtifact(kind="overlay_manifest", path=overlay_manifest_path))
    return RunnerResult(
        command="compare",
        summary=f"Completed compare run at {run_dir}",
        artifacts=artifacts,
        metadata=_to_jsonable(manifest | metadata | {"metrics": summary_metrics}),
    )
