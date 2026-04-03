from __future__ import annotations

from jd.metrics.geometry import _flatten_tokens, _require_torch


def anisotropy_score(tokens, eps: float = 1e-8):
    torch = _require_torch()
    x = _flatten_tokens(tokens)
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    similarity = x @ x.T
    mask = ~torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)
    return similarity[mask].mean()


def per_dim_variance(tokens):
    return _flatten_tokens(tokens).var(dim=0, unbiased=False)


def collapse_score(tokens, variance_floor: float = 1e-5):
    variance = per_dim_variance(tokens)
    return (variance < variance_floor).float().mean()


def pairwise_cosine_concentration(tokens, eps: float = 1e-8):
    torch = _require_torch()
    x = _flatten_tokens(tokens)
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    similarity = x @ x.T
    mask = ~torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)
    values = similarity[mask]
    return values.mean(), values.std(unbiased=False)

