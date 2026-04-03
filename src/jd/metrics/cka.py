from __future__ import annotations

from jd.metrics.geometry import _flatten_tokens, _require_torch


def linear_cka(x, y, eps: float = 1e-12):
    torch = _require_torch()
    x_flat = _flatten_tokens(x)
    y_flat = _flatten_tokens(y)
    x_flat = x_flat - x_flat.mean(dim=0, keepdim=True)
    y_flat = y_flat - y_flat.mean(dim=0, keepdim=True)
    cross = torch.linalg.norm(x_flat.T @ y_flat, ord="fro") ** 2
    x_norm = torch.linalg.norm(x_flat.T @ x_flat, ord="fro")
    y_norm = torch.linalg.norm(y_flat.T @ y_flat, ord="fro")
    return cross / (x_norm * y_norm).clamp_min(eps)

