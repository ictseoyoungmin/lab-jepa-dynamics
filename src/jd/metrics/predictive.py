from __future__ import annotations

from jd.metrics.geometry import _require_torch


def predictor_residual(prediction, target):
    return prediction - target


def residual_norm(prediction, target):
    torch = _require_torch()
    residual = predictor_residual(prediction, target)
    return torch.linalg.vector_norm(residual, dim=-1)


def uncertainty_map(prediction, target):
    return residual_norm(prediction, target)


def mask_error_curve(error_by_ratio: dict[float, float]) -> list[tuple[float, float]]:
    return sorted(error_by_ratio.items(), key=lambda item: item[0])

