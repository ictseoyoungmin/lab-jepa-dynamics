from __future__ import annotations


def _require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("torch is required for metric computation") from exc
    return torch


def _flatten_tokens(tokens):
    x = tokens.float()
    if x.ndim == 2:
        return x
    return x.reshape(-1, x.shape[-1])


def token_norm(tokens):
    return _require_torch().linalg.vector_norm(tokens, dim=-1)


def feature_norm_drift(layer_tokens):
    torch = _require_torch()
    x = layer_tokens.float()
    reduce_dims = tuple(range(1, x.ndim - 1))
    norms = torch.linalg.vector_norm(x, dim=-1).mean(dim=reduce_dims)
    return norms - norms[0]


def singular_value_spectrum(tokens, center: bool = True):
    torch = _require_torch()
    x = _flatten_tokens(tokens)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    _, singular_values, _ = torch.linalg.svd(x, full_matrices=False)
    return singular_values


def effective_rank(tokens, eps: float = 1e-12):
    torch = _require_torch()
    spectrum = singular_value_spectrum(tokens)
    probs = spectrum / spectrum.sum().clamp_min(eps)
    entropy = -(probs * probs.clamp_min(eps).log()).sum()
    return torch.exp(entropy)


def cosine_similarity_trajectory(layer_tokens, eps: float = 1e-8):
    x = layer_tokens.float().mean(dim=tuple(range(1, layer_tokens.ndim - 1)))
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (x[1:] * x[:-1]).sum(dim=-1)

