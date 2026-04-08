from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from jd.data.loaders import load_sample_tensor
from jd.utils.deps import require_module, require_torch
from jd.utils.io import ensure_dir, read_json, write_json


PALETTE = (
    (0.00, (18, 25, 38)),
    (0.25, (29, 91, 121)),
    (0.50, (63, 167, 150)),
    (0.75, (241, 196, 107)),
    (1.00, (209, 73, 54)),
)

DIVERGING_PALETTE = (
    (0.00, (43, 108, 176)),
    (0.50, (247, 247, 247)),
    (1.00, (192, 57, 43)),
)


@dataclass(slots=True)
class OverlayArtifact:
    name: str
    mode: str
    path: str
    title: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class OverlaySummary:
    name: str
    title: str
    columns: list[str]
    rows: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_image_module():
    return require_module("PIL.Image", "pip install pillow")


def _as_image_draw_module():
    return require_module("PIL.ImageDraw", "pip install pillow")


def _as_numpy():
    return require_module("numpy", "pip install numpy")


def _normalize_image_tensor(tensor):
    torch = require_torch()
    image = tensor.detach().cpu().float()
    if image.ndim != 3:
        raise ValueError(f"expected CHW image tensor, got shape {tuple(image.shape)}")
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    if image.shape[0] > 3:
        image = image[:3]
    image_min = float(image.amin())
    image_max = float(image.amax())
    if image_max - image_min > 1e-6:
        image = (image - image_min) / (image_max - image_min)
    else:
        image = torch.zeros_like(image)
    return image.clamp(0.0, 1.0)


def _tensor_to_rgb_array(tensor):
    np = _as_numpy()
    image = (_normalize_image_tensor(tensor).permute(1, 2, 0) * 255.0).round().byte().numpy()
    if image.shape[-1] != 3:
        raise ValueError(f"expected RGB image array, got shape {tuple(image.shape)}")
    return np.ascontiguousarray(image)


def _interpolate_palette(normalized_scores, *, palette=PALETTE):
    np = _as_numpy()
    flat = normalized_scores.reshape(-1)
    output = np.zeros((flat.shape[0], 3), dtype=np.float32)
    for index in range(len(palette) - 1):
        left_pos, left_color = palette[index]
        right_pos, right_color = palette[index + 1]
        mask = (flat >= left_pos) & (flat <= right_pos if index == len(palette) - 2 else flat < right_pos)
        if not mask.any():
            continue
        span = max(right_pos - left_pos, 1e-6)
        weight = ((flat[mask] - left_pos) / span).reshape(-1, 1)
        left = np.asarray(left_color, dtype=np.float32)
        right = np.asarray(right_color, dtype=np.float32)
        output[mask] = left + (right - left) * weight
    return output.reshape(normalized_scores.shape + (3,))


def _normalize_score_map(score_map):
    torch = require_torch()
    scores = score_map.detach().cpu().float()
    score_min = float(scores.amin())
    score_max = float(scores.amax())
    if score_max - score_min <= 1e-6:
        return torch.zeros_like(scores)
    return (scores - score_min) / (score_max - score_min)


def _resize_score_map(score_map, height: int, width: int):
    functional = require_module("torch.nn.functional", "pip install torch")
    scores = score_map.detach().cpu().float()
    if scores.ndim != 2:
        raise ValueError(f"expected 2D score map, got shape {tuple(scores.shape)}")
    resized = functional.interpolate(
        scores.unsqueeze(0).unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return resized[0, 0]


def _score_map_to_rgb(score_map):
    np = _as_numpy()
    normalized = _normalize_score_map(score_map).numpy()
    colors = _interpolate_palette(normalized)
    return np.ascontiguousarray(colors.clip(0, 255).astype(np.uint8))


def _normalize_signed_score_map(score_map):
    torch = require_torch()
    scores = score_map.detach().cpu().float()
    max_abs = float(scores.abs().amax())
    if max_abs <= 1e-6:
        return torch.full_like(scores, 0.5), torch.zeros_like(scores)
    normalized = (scores / (2.0 * max_abs)) + 0.5
    magnitude = scores.abs() / max_abs
    return normalized.clamp(0.0, 1.0), magnitude.clamp(0.0, 1.0)


def _signed_score_map_to_rgb(score_map):
    np = _as_numpy()
    normalized, _ = _normalize_signed_score_map(score_map)
    colors = _interpolate_palette(normalized.numpy(), palette=DIVERGING_PALETTE)
    return np.ascontiguousarray(colors.clip(0, 255).astype(np.uint8))


def _mask_map_to_rgb(mask_map):
    np = _as_numpy()
    mask = mask_map.detach().cpu().bool().numpy()
    rgb = np.zeros(mask.shape + (3,), dtype=np.uint8)
    rgb[mask] = np.asarray((52, 211, 153), dtype=np.uint8)
    return rgb


def _blend_overlay(base_rgb, overlay_rgb, alpha_map):
    np = _as_numpy()
    alpha = np.clip(alpha_map, 0.0, 1.0).astype(np.float32)[..., None]
    blended = base_rgb.astype(np.float32) * (1.0 - alpha) + overlay_rgb.astype(np.float32) * alpha
    return np.ascontiguousarray(blended.clip(0, 255).astype(np.uint8))


def _save_image(array, path: Path) -> None:
    ensure_dir(path.parent)
    _as_image_module().fromarray(array).save(path)


def _frame_grid_size(frame_count: int) -> tuple[int, int]:
    if frame_count <= 1:
        return 1, 1
    cols = min(4, max(1, math.ceil(math.sqrt(frame_count))))
    rows = math.ceil(frame_count / cols)
    return rows, cols


def _make_contact_sheet(frame_arrays):
    np = _as_numpy()
    if not frame_arrays:
        raise ValueError("cannot build a contact sheet without frames")
    rows, cols = _frame_grid_size(len(frame_arrays))
    height, width = frame_arrays[0].shape[:2]
    sheet = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
    for index, frame in enumerate(frame_arrays):
        row = index // cols
        col = index % cols
        top = row * height
        left = col * width
        sheet[top : top + height, left : left + width] = frame
    return sheet


def _make_labeled_contact_sheet(items: list[tuple[str, Any]]):
    np = _as_numpy()
    image_module = _as_image_module()
    image_draw = _as_image_draw_module()
    if not items:
        raise ValueError("cannot build a labeled contact sheet without items")
    rows, cols = _frame_grid_size(len(items))
    tile_height, tile_width = items[0][1].shape[:2]
    label_height = 24
    sheet = image_module.new(
        "RGB",
        (cols * tile_width, rows * (tile_height + label_height)),
        color=(250, 252, 253),
    )
    draw = image_draw.Draw(sheet)
    for index, (label, tile_array) in enumerate(items):
        row = index // cols
        col = index % cols
        top = row * (tile_height + label_height)
        left = col * tile_width
        draw.rectangle(
            [(left, top), (left + tile_width, top + label_height)],
            fill=(24, 32, 48),
        )
        draw.text((left + 8, top + 5), label, fill=(245, 247, 250))
        sheet.paste(image_module.fromarray(tile_array), (left, top + label_height))
    return np.ascontiguousarray(np.array(sheet))


def _make_labeled_matrix_contact_sheet(
    matrix_items: list[list[Any]],
    *,
    row_labels: list[str],
    column_labels: list[str],
):
    np = _as_numpy()
    image_module = _as_image_module()
    image_draw = _as_image_draw_module()
    if not matrix_items or not matrix_items[0]:
        raise ValueError("cannot build a matrix contact sheet without items")
    row_count = len(matrix_items)
    column_count = len(matrix_items[0])
    if len(row_labels) != row_count or len(column_labels) != column_count:
        raise ValueError("matrix label counts must match the contact sheet dimensions")
    tile_height, tile_width = matrix_items[0][0].shape[:2]
    row_label_width = 72
    column_label_height = 24
    sheet = image_module.new(
        "RGB",
        (row_label_width + column_count * tile_width, column_label_height + row_count * tile_height),
        color=(250, 252, 253),
    )
    draw = image_draw.Draw(sheet)
    for column_index, label in enumerate(column_labels):
        left = row_label_width + column_index * tile_width
        draw.rectangle(
            [(left, 0), (left + tile_width, column_label_height)],
            fill=(24, 32, 48),
        )
        draw.text((left + 8, 5), label, fill=(245, 247, 250))
    for row_index, label in enumerate(row_labels):
        top = column_label_height + row_index * tile_height
        draw.rectangle(
            [(0, top), (row_label_width, top + tile_height)],
            fill=(24, 32, 48),
        )
        draw.text((8, top + 8), label, fill=(245, 247, 250))
    for row_index, row_items in enumerate(matrix_items):
        for column_index, tile_array in enumerate(row_items):
            left = row_label_width + column_index * tile_width
            top = column_label_height + row_index * tile_height
            sheet.paste(image_module.fromarray(tile_array), (left, top))
    return np.ascontiguousarray(np.array(sheet))


def _align_temporal_maps(score_maps, frame_count: int):
    torch = require_torch()
    maps = score_maps.detach().cpu().float()
    if maps.ndim != 3:
        raise ValueError(f"expected [time, patch_row, patch_col], got shape {tuple(maps.shape)}")
    if maps.shape[0] == frame_count:
        return maps
    repeat = max(1, math.ceil(frame_count / max(1, maps.shape[0])))
    aligned = maps.repeat_interleave(repeat, dim=0)
    return aligned[:frame_count]


def _grid_shape_from_patch_count(patch_count: int) -> tuple[int, int]:
    side = int(round(math.sqrt(patch_count)))
    if side * side != patch_count:
        raise ValueError(f"cannot infer square patch grid from patch count {patch_count}")
    return side, side


def _vector_to_patch_grid(vector):
    torch = require_torch()
    values = vector.detach().cpu().float().reshape(-1)
    grid_height, grid_width = _grid_shape_from_patch_count(values.numel())
    return values.reshape(grid_height, grid_width)


def _topk_rows_2d(score_map, *, top_k: int = 5) -> list[dict[str, Any]]:
    torch = require_torch()
    scores = score_map.detach().cpu().float()
    height, width = scores.shape
    flat = scores.reshape(-1)
    count = min(top_k, flat.numel())
    values, indices = torch.topk(flat, k=count)
    rows = []
    for rank, (value, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        row = int(index // width)
        col = int(index % width)
        rows.append({"rank": rank, "row": row, "col": col, "score": float(value)})
    return rows


def _topk_rows_3d(score_volume, *, top_k: int = 5) -> list[dict[str, Any]]:
    torch = require_torch()
    scores = score_volume.detach().cpu().float()
    frames, height, width = scores.shape
    flat = scores.reshape(-1)
    count = min(top_k, flat.numel())
    values, indices = torch.topk(flat, k=count)
    rows = []
    frame_stride = height * width
    for rank, (value, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        frame = int(index // frame_stride)
        spatial = int(index % frame_stride)
        row = int(spatial // width)
        col = int(spatial % width)
        rows.append({"rank": rank, "frame": frame, "row": row, "col": col, "score": float(value)})
    return rows


def _masked_positions_2d(mask_map):
    torch = require_torch()
    positions = torch.nonzero(mask_map.detach().cpu().bool(), as_tuple=False)
    return [(int(row), int(col)) for row, col in positions.tolist()]


def _masked_positions_3d(mask_map):
    torch = require_torch()
    positions = torch.nonzero(mask_map.detach().cpu().bool(), as_tuple=False)
    return [(int(time_index), int(row), int(col)) for time_index, row, col in positions.tolist()]


def _cosine_scores(prediction_tokens, target_tokens):
    functional = require_module("torch.nn.functional", "pip install torch")
    prediction = prediction_tokens.detach().cpu().float()
    target = target_tokens.detach().cpu().float()
    return functional.cosine_similarity(prediction, target, dim=-1)


def _residual_summary_rows_2d(
    residual_tokens,
    prediction_tokens,
    target_tokens,
    mask_map,
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    torch = require_torch()
    residual = residual_tokens.detach().cpu().float()
    prediction = prediction_tokens.detach().cpu().float()
    target = target_tokens.detach().cpu().float()
    positions = _masked_positions_2d(mask_map)
    count = min(residual.shape[0], prediction.shape[0], target.shape[0], len(positions))
    if count <= 0:
        return []

    residual_norms = torch.linalg.vector_norm(residual[:count], dim=-1)
    prediction_norms = torch.linalg.vector_norm(prediction[:count], dim=-1)
    target_norms = torch.linalg.vector_norm(target[:count], dim=-1)
    cosine_scores = _cosine_scores(prediction[:count], target[:count])

    top_count = min(top_k, count)
    values, indices = torch.topk(residual_norms, k=top_count)
    rows = []
    for rank, (value, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        row, col = positions[index]
        rows.append(
            {
                "rank": rank,
                "token": int(index),
                "row": row,
                "col": col,
                "residual_norm": float(value),
                "cosine": float(cosine_scores[index].item()),
                "pred_norm": float(prediction_norms[index].item()),
                "target_norm": float(target_norms[index].item()),
            }
        )
    return rows


def _residual_summary_rows_3d(
    residual_tokens,
    prediction_tokens,
    target_tokens,
    mask_map,
    *,
    top_k: int = 5,
    tubelet_size: int = 1,
    num_frames: int | None = None,
) -> list[dict[str, Any]]:
    torch = require_torch()
    residual = residual_tokens.detach().cpu().float()
    prediction = prediction_tokens.detach().cpu().float()
    target = target_tokens.detach().cpu().float()
    positions = _masked_positions_3d(mask_map)
    count = min(residual.shape[0], prediction.shape[0], target.shape[0], len(positions))
    if count <= 0:
        return []

    residual_norms = torch.linalg.vector_norm(residual[:count], dim=-1)
    prediction_norms = torch.linalg.vector_norm(prediction[:count], dim=-1)
    target_norms = torch.linalg.vector_norm(target[:count], dim=-1)
    cosine_scores = _cosine_scores(prediction[:count], target[:count])

    top_count = min(top_k, count)
    values, indices = torch.topk(residual_norms, k=top_count)
    rows = []
    total_frames = int(num_frames) if num_frames is not None else None
    stride = max(1, int(tubelet_size))
    for rank, (value, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        time_index, row, col = positions[index]
        frame_start = time_index * stride
        frame_end = frame_start + stride - 1
        if total_frames is not None:
            frame_end = min(frame_end, total_frames - 1)
        rows.append(
            {
                "rank": rank,
                "token": int(index),
                "time_index": time_index,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "row": row,
                "col": col,
                "residual_norm": float(value),
                "cosine": float(cosine_scores[index].item()),
                "pred_norm": float(prediction_norms[index].item()),
                "target_norm": float(target_norms[index].item()),
            }
        )
    return rows


def _render_scalar_overlay_pair(
    overlay_dir: Path,
    base_rgb,
    score_map,
    *,
    stem: str,
    overlay_title: str,
    heatmap_title: str,
    mode: str,
    metadata: dict[str, Any],
) -> list[OverlayArtifact]:
    resized = _resize_score_map(score_map, base_rgb.shape[0], base_rgb.shape[1])
    heatmap_rgb = _score_map_to_rgb(resized)
    alpha_map = _normalize_score_map(resized).numpy() * 0.78
    blended = _blend_overlay(base_rgb, heatmap_rgb, alpha_map)
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    heatmap_path = overlay_dir / f"{stem}_heatmap.png"
    _save_image(blended, overlay_path)
    _save_image(heatmap_rgb, heatmap_path)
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


def _render_signed_overlay_pair(
    overlay_dir: Path,
    base_rgb,
    score_map,
    *,
    stem: str,
    overlay_title: str,
    heatmap_title: str,
    mode: str,
    metadata: dict[str, Any],
) -> list[OverlayArtifact]:
    resized = _resize_score_map(score_map, base_rgb.shape[0], base_rgb.shape[1])
    heatmap_rgb = _signed_score_map_to_rgb(resized)
    _, magnitude = _normalize_signed_score_map(resized)
    alpha_map = magnitude.numpy() * 0.82
    blended = _blend_overlay(base_rgb, heatmap_rgb, alpha_map)
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    heatmap_path = overlay_dir / f"{stem}_heatmap.png"
    _save_image(blended, overlay_path)
    _save_image(heatmap_rgb, heatmap_path)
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


def _render_mask_overlay(
    overlay_dir: Path,
    base_rgb,
    mask_map,
    *,
    stem: str,
    title: str,
    metadata: dict[str, Any],
) -> OverlayArtifact:
    resized_mask = _resize_score_map(mask_map.float(), base_rgb.shape[0], base_rgb.shape[1])
    overlay_rgb = _mask_map_to_rgb(resized_mask > 0.25)
    alpha_map = (resized_mask.numpy() > 0.25).astype(float) * 0.55
    blended = _blend_overlay(base_rgb, overlay_rgb, alpha_map)
    overlay_path = overlay_dir / f"{stem}.png"
    _save_image(blended, overlay_path)
    return OverlayArtifact(
        name=stem,
        mode="mask",
        path=str(overlay_path),
        title=title,
        metadata=metadata,
    )


def _extract_cls_attention_map(attention_tensor):
    attention = attention_tensor.detach().cpu().float()
    if attention.ndim != 5:
        raise ValueError(f"expected [layer, batch, head, token, token], got shape {tuple(attention.shape)}")
    cls_attention = attention[-1, 0, :, 0, 1:].mean(dim=0)
    return _vector_to_patch_grid(cls_attention)


def _extract_cls_attention_head_maps(attention_tensor):
    attention = attention_tensor.detach().cpu().float()
    if attention.ndim != 5:
        raise ValueError(f"expected [layer, batch, head, token, token], got shape {tuple(attention.shape)}")
    cls_by_head = attention[-1, 0, :, 0, 1:]
    return [_vector_to_patch_grid(head_scores) for head_scores in cls_by_head]


def _extract_cls_attention_layer_maps(attention_tensor):
    attention = attention_tensor.detach().cpu().float()
    if attention.ndim != 5:
        raise ValueError(f"expected [layer, batch, head, token, token], got shape {tuple(attention.shape)}")
    return [_vector_to_patch_grid(layer_attention[0, :, 0, 1:].mean(dim=0)) for layer_attention in attention]


def _extract_attention_rollout_map(attention_tensor):
    torch = require_torch()
    attention = attention_tensor.detach().cpu().float()
    if attention.ndim != 5:
        raise ValueError(f"expected [layer, batch, head, token, token], got shape {tuple(attention.shape)}")
    token_count = attention.shape[-1]
    eye = torch.eye(token_count, dtype=attention.dtype)
    rollout = None
    for layer_attention in attention[:, 0]:
        mean_attention = layer_attention.mean(dim=0)
        mean_attention = mean_attention + eye
        mean_attention = mean_attention / mean_attention.sum(dim=-1, keepdim=True)
        rollout = mean_attention if rollout is None else mean_attention @ rollout
    cls_rollout = rollout[0, 1:]
    return _vector_to_patch_grid(cls_rollout)


def _extract_attention_rollout_layer_maps(attention_tensor):
    torch = require_torch()
    attention = attention_tensor.detach().cpu().float()
    if attention.ndim != 5:
        raise ValueError(f"expected [layer, batch, head, token, token], got shape {tuple(attention.shape)}")
    token_count = attention.shape[-1]
    eye = torch.eye(token_count, dtype=attention.dtype)
    rollout = None
    layer_maps = []
    for layer_attention in attention[:, 0]:
        mean_attention = layer_attention.mean(dim=0)
        mean_attention = mean_attention + eye
        mean_attention = mean_attention / mean_attention.sum(dim=-1, keepdim=True)
        rollout = mean_attention if rollout is None else mean_attention @ rollout
        layer_maps.append(_vector_to_patch_grid(rollout[0, 1:]))
    return layer_maps


def _extract_attention_rollout_head_layer_maps(attention_tensor):
    torch = require_torch()
    attention = attention_tensor.detach().cpu().float()
    if attention.ndim != 5:
        raise ValueError(f"expected [layer, batch, head, token, token], got shape {tuple(attention.shape)}")
    _, _, head_count, token_count, _ = attention.shape
    eye = torch.eye(token_count, dtype=attention.dtype)
    rollouts = [None for _ in range(head_count)]
    head_layer_maps = [[] for _ in range(head_count)]
    for layer_attention in attention[:, 0]:
        for head_index in range(head_count):
            head_attention = layer_attention[head_index]
            head_attention = head_attention + eye
            head_attention = head_attention / head_attention.sum(dim=-1, keepdim=True)
            rollouts[head_index] = head_attention if rollouts[head_index] is None else head_attention @ rollouts[head_index]
            head_layer_maps[head_index].append(_vector_to_patch_grid(rollouts[head_index][0, 1:]))
    return head_layer_maps


def _attention_head_summary_rows(attention_tensor) -> list[dict[str, Any]]:
    torch = require_torch()
    attention = attention_tensor.detach().cpu().float()
    if attention.ndim != 5:
        raise ValueError(f"expected [layer, batch, head, token, token], got shape {tuple(attention.shape)}")
    cls_by_head = attention[-1, 0, :, 0, 1:]
    rows = []
    for head_index, head_scores in enumerate(cls_by_head):
        probabilities = head_scores / head_scores.sum().clamp_min(1e-12)
        entropy = -torch.sum(probabilities * probabilities.clamp_min(1e-12).log()).item()
        peak_score, peak_index = torch.max(head_scores, dim=0)
        grid_height, grid_width = _grid_shape_from_patch_count(head_scores.numel())
        peak_row = int(peak_index.item() // grid_width)
        peak_col = int(peak_index.item() % grid_width)
        rows.append(
            {
                "head": int(head_index),
                "peak_row": peak_row,
                "peak_col": peak_col,
                "peak_score": float(peak_score.item()),
                "entropy": float(entropy),
            }
        )
    rows.sort(key=lambda item: item["peak_score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def _attention_progression_rows(maps, *, label: str = "layer") -> list[dict[str, Any]]:
    torch = require_torch()
    rows = []
    previous = None
    for index, score_map in enumerate(maps, start=1):
        scores = score_map.detach().cpu().float()
        flat = scores.reshape(-1)
        probabilities = flat / flat.sum().clamp_min(1e-12)
        entropy = -torch.sum(probabilities * probabilities.clamp_min(1e-12).log()).item()
        peak_score, peak_index = torch.max(flat, dim=0)
        height, width = scores.shape
        peak_row = int(peak_index.item() // width)
        peak_col = int(peak_index.item() % width)
        row = {
            label: int(index),
            "peak_row": peak_row,
            "peak_col": peak_col,
            "peak_score": float(peak_score.item()),
            "entropy": float(entropy),
        }
        row["mean_abs_delta_from_prev"] = (
            float((scores - previous).abs().mean().item()) if previous is not None else None
        )
        rows.append(row)
        previous = scores
    return rows


def _attention_rollout_head_summary_rows(attention_tensor) -> list[dict[str, Any]]:
    head_layer_maps = _extract_attention_rollout_head_layer_maps(attention_tensor)
    rows = []
    for head_index, maps in enumerate(head_layer_maps):
        if not maps:
            continue
        progression_rows = _attention_progression_rows(maps)
        final_row = progression_rows[-1]
        deltas = [
            float(row["mean_abs_delta_from_prev"])
            for row in progression_rows
            if row.get("mean_abs_delta_from_prev") is not None
        ]
        rows.append(
            {
                "head": int(head_index),
                "peak_row": final_row["peak_row"],
                "peak_col": final_row["peak_col"],
                "peak_score": final_row["peak_score"],
                "entropy": final_row["entropy"],
                "mean_abs_delta_per_layer": (sum(deltas) / len(deltas)) if deltas else 0.0,
            }
        )
    rows.sort(key=lambda item: item["peak_score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def _attention_rollout_head_progression_rows(attention_tensor) -> list[dict[str, Any]]:
    head_layer_maps = _extract_attention_rollout_head_layer_maps(attention_tensor)
    rows = []
    for head_index, maps in enumerate(head_layer_maps):
        for row in _attention_progression_rows(maps):
            rows.append(
                {
                    "head": int(head_index),
                    "layer": int(row["layer"]),
                    "peak_row": row["peak_row"],
                    "peak_col": row["peak_col"],
                    "peak_score": row["peak_score"],
                    "entropy": row["entropy"],
                    "mean_abs_delta_from_prev": row["mean_abs_delta_from_prev"],
                }
            )
    return rows


def _render_image_overlays(
    overlay_dir: Path,
    sample_tensor,
    tensors: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[list[OverlayArtifact], list[OverlaySummary]]:
    torch = require_torch()
    if sample_tensor.ndim != 4:
        raise ValueError(f"expected 4D image batch, got shape {tuple(sample_tensor.shape)}")
    image_tensor = sample_tensor[0]
    base_rgb = _tensor_to_rgb_array(image_tensor)
    height, width = base_rgb.shape[:2]
    artifacts: list[OverlayArtifact] = []
    summaries: list[OverlaySummary] = []

    preview_path = overlay_dir / "input_preview.png"
    _save_image(base_rgb, preview_path)
    artifacts.append(
        OverlayArtifact(
            name="input_preview",
            mode="preview",
            path=str(preview_path),
            title="Input Preview",
            metadata={"frames": 1, "height": height, "width": width},
        )
    )

    uncertainty = tensors.get("uncertainty_map")
    if isinstance(uncertainty, torch.Tensor) and uncertainty.ndim >= 3:
        patch_scores = uncertainty[0]
        artifacts.extend(
            _render_scalar_overlay_pair(
                overlay_dir,
                base_rgb,
                patch_scores,
                stem="uncertainty",
                overlay_title="Uncertainty Overlay",
                heatmap_title="Uncertainty Heatmap",
                mode="uncertainty",
                metadata={"source": "uncertainty_map"},
            )
        )
        summaries.append(
            OverlaySummary(
                name="top_uncertainty_patches",
                title="Top Uncertainty Patches",
                columns=["rank", "row", "col", "score"],
                rows=_topk_rows_2d(patch_scores),
                metadata={"source": "uncertainty_map"},
            )
        )

    mask_map = tensors.get("mask_map")
    if isinstance(mask_map, torch.Tensor) and mask_map.ndim >= 3:
        artifacts.append(
            _render_mask_overlay(
                overlay_dir,
                base_rgb,
                mask_map[0],
                stem="mask_overlay",
                title="Mask Overlay",
                metadata={"source": "mask_map"},
            )
        )
        residual = tensors.get("residual")
        prediction = tensors.get("prediction")
        target = tensors.get("target")
        if (
            isinstance(residual, torch.Tensor)
            and isinstance(prediction, torch.Tensor)
            and isinstance(target, torch.Tensor)
            and residual.ndim >= 3
            and prediction.ndim >= 3
            and target.ndim >= 3
        ):
            summaries.append(
                OverlaySummary(
                    name="top_residual_tokens",
                    title="Top Residual Target Tokens",
                    columns=["rank", "token", "row", "col", "residual_norm", "cosine", "pred_norm", "target_norm"],
                    rows=_residual_summary_rows_2d(
                        residual[0],
                        prediction[0],
                        target[0],
                        mask_map[0],
                    ),
                    metadata={"source": "residual", "localization": "masked_target_positions"},
                )
            )

    attention = tensors.get("attention")
    if isinstance(attention, torch.Tensor) and attention.ndim == 5 and attention.numel() > 0:
        cls_attention_map = _extract_cls_attention_map(attention)
        artifacts.extend(
            _render_scalar_overlay_pair(
                overlay_dir,
                base_rgb,
                cls_attention_map,
                stem="attention",
                overlay_title="CLS Attention Overlay",
                heatmap_title="CLS Attention Heatmap",
                mode="attention",
                metadata={"source": "attention", "variant": "last_layer_cls_mean"},
            )
        )
        summaries.append(
            OverlaySummary(
                name="top_attention_patches",
                title="Top Attention Patches",
                columns=["rank", "row", "col", "score"],
                rows=_topk_rows_2d(cls_attention_map),
                metadata={"source": "attention", "variant": "last_layer_cls_mean"},
            )
        )

        layer_maps = _extract_cls_attention_layer_maps(attention)
        layer_heatmaps = []
        layer_overlays = []
        for layer_index, layer_map in enumerate(layer_maps, start=1):
            resized = _resize_score_map(layer_map, height, width)
            heatmap_rgb = _score_map_to_rgb(resized)
            overlay_rgb = _blend_overlay(base_rgb, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78)
            layer_heatmaps.append((f"Layer {layer_index}", heatmap_rgb))
            layer_overlays.append((f"Layer {layer_index}", overlay_rgb))

        attention_layers_heatmap_path = overlay_dir / "attention_layers_heatmap.png"
        attention_layers_overlay_path = overlay_dir / "attention_layers_overlay.png"
        _save_image(_make_labeled_contact_sheet(layer_heatmaps), attention_layers_heatmap_path)
        _save_image(_make_labeled_contact_sheet(layer_overlays), attention_layers_overlay_path)
        artifacts.extend(
            [
                OverlayArtifact(
                    name="attention_layers_heatmap",
                    mode="attention_layers",
                    path=str(attention_layers_heatmap_path),
                    title="Layer-Wise CLS Attention Heatmaps",
                    metadata={"source": "attention", "variant": "layer_cls_mean", "layer_count": len(layer_maps)},
                ),
                OverlayArtifact(
                    name="attention_layers_overlay",
                    mode="attention_layers",
                    path=str(attention_layers_overlay_path),
                    title="Layer-Wise CLS Attention Overlays",
                    metadata={"source": "attention", "variant": "layer_cls_mean", "layer_count": len(layer_maps)},
                ),
            ]
        )
        summaries.append(
            OverlaySummary(
                name="attention_layer_progression",
                title="Attention Layer Progression",
                columns=["layer", "peak_row", "peak_col", "peak_score", "entropy", "mean_abs_delta_from_prev"],
                rows=_attention_progression_rows(layer_maps),
                metadata={"source": "attention", "variant": "layer_cls_mean"},
            )
        )

        rollout_map = _extract_attention_rollout_map(attention)
        artifacts.extend(
            _render_scalar_overlay_pair(
                overlay_dir,
                base_rgb,
                rollout_map,
                stem="attention_rollout",
                overlay_title="Attention Rollout Overlay",
                heatmap_title="Attention Rollout Heatmap",
                mode="attention_rollout",
                metadata={"source": "attention", "variant": "rollout"},
            )
        )
        summaries.append(
            OverlaySummary(
                name="top_attention_rollout_patches",
                title="Top Attention Rollout Patches",
                columns=["rank", "row", "col", "score"],
                rows=_topk_rows_2d(rollout_map),
                metadata={"source": "attention", "variant": "rollout"},
            )
        )

        rollout_layer_maps = _extract_attention_rollout_layer_maps(attention)
        rollout_layer_heatmaps = []
        rollout_layer_overlays = []
        for layer_index, layer_map in enumerate(rollout_layer_maps, start=1):
            resized = _resize_score_map(layer_map, height, width)
            heatmap_rgb = _score_map_to_rgb(resized)
            overlay_rgb = _blend_overlay(base_rgb, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78)
            rollout_layer_heatmaps.append((f"Layer {layer_index}", heatmap_rgb))
            rollout_layer_overlays.append((f"Layer {layer_index}", overlay_rgb))

        attention_rollout_layers_heatmap_path = overlay_dir / "attention_rollout_layers_heatmap.png"
        attention_rollout_layers_overlay_path = overlay_dir / "attention_rollout_layers_overlay.png"
        _save_image(_make_labeled_contact_sheet(rollout_layer_heatmaps), attention_rollout_layers_heatmap_path)
        _save_image(_make_labeled_contact_sheet(rollout_layer_overlays), attention_rollout_layers_overlay_path)
        artifacts.extend(
            [
                OverlayArtifact(
                    name="attention_rollout_layers_heatmap",
                    mode="attention_rollout_layers",
                    path=str(attention_rollout_layers_heatmap_path),
                    title="Layer-Wise Attention Rollout Heatmaps",
                    metadata={"source": "attention", "variant": "rollout_progression", "layer_count": len(rollout_layer_maps)},
                ),
                OverlayArtifact(
                    name="attention_rollout_layers_overlay",
                    mode="attention_rollout_layers",
                    path=str(attention_rollout_layers_overlay_path),
                    title="Layer-Wise Attention Rollout Overlays",
                    metadata={"source": "attention", "variant": "rollout_progression", "layer_count": len(rollout_layer_maps)},
                ),
            ]
        )
        summaries.append(
            OverlaySummary(
                name="attention_rollout_progression",
                title="Attention Rollout Progression",
                columns=["layer", "peak_row", "peak_col", "peak_score", "entropy", "mean_abs_delta_from_prev"],
                rows=_attention_progression_rows(rollout_layer_maps),
                metadata={"source": "attention", "variant": "rollout_progression"},
            )
        )

        head_maps = _extract_cls_attention_head_maps(attention)
        head_heatmaps = []
        head_overlays = []
        for head_index, head_map in enumerate(head_maps):
            resized = _resize_score_map(head_map, height, width)
            heatmap_rgb = _score_map_to_rgb(resized)
            overlay_rgb = _blend_overlay(base_rgb, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78)
            head_heatmaps.append((f"Head {head_index}", heatmap_rgb))
            head_overlays.append((f"Head {head_index}", overlay_rgb))

        head_heatmap_sheet_path = overlay_dir / "attention_heads_heatmap.png"
        head_overlay_sheet_path = overlay_dir / "attention_heads_overlay.png"
        _save_image(_make_labeled_contact_sheet(head_heatmaps), head_heatmap_sheet_path)
        _save_image(_make_labeled_contact_sheet(head_overlays), head_overlay_sheet_path)
        artifacts.extend(
            [
                OverlayArtifact(
                    name="attention_heads_heatmap",
                    mode="attention_heads",
                    path=str(head_heatmap_sheet_path),
                    title="Per-Head Attention Heatmaps",
                    metadata={"source": "attention", "variant": "last_layer_cls_per_head", "head_count": len(head_maps)},
                ),
                OverlayArtifact(
                    name="attention_heads_overlay",
                    mode="attention_heads",
                    path=str(head_overlay_sheet_path),
                    title="Per-Head Attention Overlays",
                    metadata={"source": "attention", "variant": "last_layer_cls_per_head", "head_count": len(head_maps)},
                ),
            ]
        )
        summaries.append(
            OverlaySummary(
                name="attention_head_ranking",
                title="Attention Head Ranking",
                columns=["rank", "head", "peak_row", "peak_col", "peak_score", "entropy"],
                rows=_attention_head_summary_rows(attention),
                metadata={"source": "attention", "variant": "last_layer_cls_per_head"},
            )
        )

        rollout_head_layer_maps = _extract_attention_rollout_head_layer_maps(attention)
        rollout_head_heatmaps = []
        rollout_head_overlays = []
        for head_index, maps in enumerate(rollout_head_layer_maps):
            if not maps:
                continue
            final_map = maps[-1]
            resized = _resize_score_map(final_map, height, width)
            heatmap_rgb = _score_map_to_rgb(resized)
            overlay_rgb = _blend_overlay(base_rgb, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78)
            rollout_head_heatmaps.append((f"Head {head_index}", heatmap_rgb))
            rollout_head_overlays.append((f"Head {head_index}", overlay_rgb))

        attention_rollout_heads_heatmap_path = overlay_dir / "attention_rollout_heads_heatmap.png"
        attention_rollout_heads_overlay_path = overlay_dir / "attention_rollout_heads_overlay.png"
        _save_image(_make_labeled_contact_sheet(rollout_head_heatmaps), attention_rollout_heads_heatmap_path)
        _save_image(_make_labeled_contact_sheet(rollout_head_overlays), attention_rollout_heads_overlay_path)
        artifacts.extend(
            [
                OverlayArtifact(
                    name="attention_rollout_heads_heatmap",
                    mode="attention_rollout_heads",
                    path=str(attention_rollout_heads_heatmap_path),
                    title="Per-Head Attention Rollout Heatmaps",
                    metadata={"source": "attention", "variant": "rollout_per_head", "head_count": len(rollout_head_heatmaps)},
                ),
                OverlayArtifact(
                    name="attention_rollout_heads_overlay",
                    mode="attention_rollout_heads",
                    path=str(attention_rollout_heads_overlay_path),
                    title="Per-Head Attention Rollout Overlays",
                    metadata={"source": "attention", "variant": "rollout_per_head", "head_count": len(rollout_head_overlays)},
                ),
            ]
        )
        summaries.append(
            OverlaySummary(
                name="attention_rollout_head_ranking",
                title="Attention Rollout Head Ranking",
                columns=["rank", "head", "peak_row", "peak_col", "peak_score", "entropy", "mean_abs_delta_per_layer"],
                rows=_attention_rollout_head_summary_rows(attention),
                metadata={"source": "attention", "variant": "rollout_per_head"},
            )
        )

        if rollout_head_layer_maps and rollout_head_layer_maps[0]:
            rollout_head_layer_heatmaps = []
            rollout_head_layer_overlays = []
            for maps in rollout_head_layer_maps:
                row_heatmaps = []
                row_overlays = []
                for layer_map in maps:
                    resized = _resize_score_map(layer_map, height, width)
                    heatmap_rgb = _score_map_to_rgb(resized)
                    overlay_rgb = _blend_overlay(base_rgb, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78)
                    row_heatmaps.append(heatmap_rgb)
                    row_overlays.append(overlay_rgb)
                rollout_head_layer_heatmaps.append(row_heatmaps)
                rollout_head_layer_overlays.append(row_overlays)

            head_count = len(rollout_head_layer_maps)
            layer_count = len(rollout_head_layer_maps[0])
            row_labels = [f"Head {head_index}" for head_index in range(head_count)]
            column_labels = [f"Layer {layer_index}" for layer_index in range(1, layer_count + 1)]
            attention_rollout_head_layers_heatmap_path = overlay_dir / "attention_rollout_head_layers_heatmap.png"
            attention_rollout_head_layers_overlay_path = overlay_dir / "attention_rollout_head_layers_overlay.png"
            _save_image(
                _make_labeled_matrix_contact_sheet(
                    rollout_head_layer_heatmaps,
                    row_labels=row_labels,
                    column_labels=column_labels,
                ),
                attention_rollout_head_layers_heatmap_path,
            )
            _save_image(
                _make_labeled_matrix_contact_sheet(
                    rollout_head_layer_overlays,
                    row_labels=row_labels,
                    column_labels=column_labels,
                ),
                attention_rollout_head_layers_overlay_path,
            )
            artifacts.extend(
                [
                    OverlayArtifact(
                        name="attention_rollout_head_layers_heatmap",
                        mode="attention_rollout_head_layers",
                        path=str(attention_rollout_head_layers_heatmap_path),
                        title="Per-Head Rollout Progression Heatmaps",
                        metadata={
                            "source": "attention",
                            "variant": "rollout_per_head_progression",
                            "head_count": head_count,
                            "layer_count": layer_count,
                        },
                    ),
                    OverlayArtifact(
                        name="attention_rollout_head_layers_overlay",
                        mode="attention_rollout_head_layers",
                        path=str(attention_rollout_head_layers_overlay_path),
                        title="Per-Head Rollout Progression Overlays",
                        metadata={
                            "source": "attention",
                            "variant": "rollout_per_head_progression",
                            "head_count": head_count,
                            "layer_count": layer_count,
                        },
                    ),
                ]
            )
            summaries.append(
                OverlaySummary(
                    name="attention_rollout_head_progression",
                    title="Attention Rollout Head Progression",
                    columns=["head", "layer", "peak_row", "peak_col", "peak_score", "entropy", "mean_abs_delta_from_prev"],
                    rows=_attention_rollout_head_progression_rows(attention),
                    metadata={"source": "attention", "variant": "rollout_per_head_progression"},
                )
            )

    return artifacts, summaries


def _render_video_overlays(
    overlay_dir: Path,
    sample_tensor,
    tensors: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[list[OverlayArtifact], list[OverlaySummary]]:
    torch = require_torch()
    if sample_tensor.ndim != 5:
        raise ValueError(f"expected 5D video batch, got shape {tuple(sample_tensor.shape)}")
    frames = sample_tensor[0]
    base_frames = [_tensor_to_rgb_array(frame) for frame in frames]
    frame_count = len(base_frames)
    frame_height, frame_width = base_frames[0].shape[:2]
    artifacts: list[OverlayArtifact] = []
    summaries: list[OverlaySummary] = []

    preview_sheet = _make_contact_sheet(base_frames)
    preview_path = overlay_dir / "input_preview.png"
    _save_image(preview_sheet, preview_path)
    artifacts.append(
        OverlayArtifact(
            name="input_preview",
            mode="preview",
            path=str(preview_path),
            title="Input Frames",
            metadata={"frames": frame_count, "height": frame_height, "width": frame_width},
        )
    )

    uncertainty = tensors.get("uncertainty_map")
    if isinstance(uncertainty, torch.Tensor) and uncertainty.ndim >= 4:
        score_maps = _align_temporal_maps(uncertainty[0], frame_count)
        overlay_frames = []
        heatmap_frames = []
        for frame, score_map in zip(base_frames, score_maps):
            resized = _resize_score_map(score_map, frame_height, frame_width)
            heatmap_rgb = _score_map_to_rgb(resized)
            overlay_frames.append(
                _blend_overlay(frame, heatmap_rgb, _normalize_score_map(resized).numpy() * 0.78)
            )
            heatmap_frames.append(heatmap_rgb)
        overlay_path = overlay_dir / "uncertainty_overlay.png"
        heatmap_path = overlay_dir / "uncertainty_heatmap.png"
        _save_image(_make_contact_sheet(overlay_frames), overlay_path)
        _save_image(_make_contact_sheet(heatmap_frames), heatmap_path)
        artifacts.extend(
            [
                OverlayArtifact(
                    name="uncertainty_overlay",
                    mode="uncertainty",
                    path=str(overlay_path),
                    title="Temporal Uncertainty Overlay",
                    metadata={"source": "uncertainty_map", "frames": frame_count},
                ),
                OverlayArtifact(
                    name="uncertainty_heatmap",
                    mode="heatmap",
                    path=str(heatmap_path),
                    title="Temporal Uncertainty Heatmap",
                    metadata={"source": "uncertainty_map", "frames": frame_count},
                ),
            ]
        )
        summaries.append(
            OverlaySummary(
                name="top_temporal_uncertainty",
                title="Top Temporal Uncertainty Hotspots",
                columns=["rank", "frame", "row", "col", "score"],
                rows=_topk_rows_3d(score_maps),
                metadata={"source": "uncertainty_map"},
            )
        )

    mask_map = tensors.get("mask_map")
    if isinstance(mask_map, torch.Tensor) and mask_map.ndim >= 4:
        aligned_masks = _align_temporal_maps(mask_map[0].float(), frame_count)
        overlay_frames = []
        for frame, mask in zip(base_frames, aligned_masks):
            resized = _resize_score_map(mask, frame_height, frame_width)
            mask_rgb = _mask_map_to_rgb(resized > 0.25)
            overlay_frames.append(_blend_overlay(frame, mask_rgb, (resized.numpy() > 0.25).astype(float) * 0.55))
        mask_path = overlay_dir / "mask_overlay.png"
        _save_image(_make_contact_sheet(overlay_frames), mask_path)
        artifacts.append(
            OverlayArtifact(
                name="mask_overlay",
                mode="mask",
                path=str(mask_path),
                title="Temporal Mask Overlay",
                metadata={"source": "mask_map", "frames": frame_count},
            )
        )
        residual = tensors.get("residual")
        prediction = tensors.get("prediction")
        target = tensors.get("target")
        adapter_config = metadata.get("adapter_config", {})
        if (
            isinstance(residual, torch.Tensor)
            and isinstance(prediction, torch.Tensor)
            and isinstance(target, torch.Tensor)
            and residual.ndim >= 3
            and prediction.ndim >= 3
            and target.ndim >= 3
        ):
            summaries.append(
                OverlaySummary(
                    name="top_temporal_residual_tokens",
                    title="Top Temporal Residual Tokens",
                    columns=[
                        "rank",
                        "token",
                        "time_index",
                        "frame_start",
                        "frame_end",
                        "row",
                        "col",
                        "residual_norm",
                        "cosine",
                        "pred_norm",
                        "target_norm",
                    ],
                    rows=_residual_summary_rows_3d(
                        residual[0],
                        prediction[0],
                        target[0],
                        mask_map[0],
                        tubelet_size=int(adapter_config.get("tubelet_size", 1)),
                        num_frames=int(metadata.get("sample_shape", [0, frame_count])[1]) if metadata.get("sample_shape") else frame_count,
                    ),
                    metadata={"source": "residual", "localization": "masked_target_positions"},
                )
            )

    return artifacts, summaries


def ensure_run_overlays(run_dir: Path) -> Path | None:
    tensors_path = run_dir / "tensors.pt"
    metadata_path = run_dir / "metadata.json"
    if not tensors_path.exists() or not metadata_path.exists():
        return None

    metadata = read_json(metadata_path)
    sample_path = metadata.get("sample_path")
    if not sample_path:
        return None

    torch = require_torch()
    tensors = torch.load(tensors_path, map_location="cpu", weights_only=False)
    if not isinstance(tensors, dict):
        return None

    adapter_config = metadata.get("adapter_config", {})
    image_size = adapter_config.get("image_size")
    num_frames = adapter_config.get("num_frames")
    sample_tensor = load_sample_tensor(Path(sample_path), image_size=image_size, num_frames=num_frames)
    overlay_dir = ensure_dir(run_dir / "overlays")

    if sample_tensor.ndim == 4:
        artifacts, summaries = _render_image_overlays(overlay_dir, sample_tensor, tensors, metadata)
        input_kind = "image"
    elif sample_tensor.ndim == 5:
        artifacts, summaries = _render_video_overlays(overlay_dir, sample_tensor, tensors, metadata)
        input_kind = "video"
    else:
        return None

    manifest = {
        "status": "ok",
        "input_kind": input_kind,
        "sample_path": sample_path,
        "artifacts": [asdict(artifact) for artifact in artifacts],
        "summaries": [asdict(summary) for summary in summaries],
    }
    manifest_path = overlay_dir / "manifest.json"
    write_json(manifest_path, manifest)
    return manifest_path


def relative_overlay_path(run_dir: Path, target: str | os.PathLike[str]) -> str:
    return Path(os.path.relpath(Path(target), run_dir)).as_posix()
