from __future__ import annotations

from jd.metrics.geometry import _require_torch


def temporal_feature_velocity(frame_tokens):
    return _require_torch().diff(frame_tokens, dim=0)


def temporal_feature_speed(frame_tokens):
    torch = _require_torch()
    velocity = temporal_feature_velocity(frame_tokens)
    return torch.linalg.vector_norm(velocity, dim=-1)


def temporal_feature_acceleration(frame_tokens):
    return _require_torch().diff(temporal_feature_velocity(frame_tokens), dim=0)


def horizon_fidelity(prediction, target):
    torch = _require_torch()
    residual = prediction - target
    return 1.0 / (1.0 + torch.linalg.vector_norm(residual, dim=-1).mean())

