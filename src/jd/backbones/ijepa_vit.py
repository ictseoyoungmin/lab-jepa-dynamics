from __future__ import annotations

from dataclasses import asdict, dataclass

from jd.backbones.dino_vit import DinoViTConfig, DinoVisionTransformer, build_dino_vit_config
from jd.utils.deps import require_torch


@dataclass(frozen=True, slots=True)
class IJEPAConfig(DinoViTConfig):
    predictor_hidden_dim: int = 768
    predictor_depth: int = 2
    mask_ratio: float = 0.25
    target_block_height: int | None = None
    target_block_width: int | None = None


def build_ijepa_config(
    encoder_state: dict,
    predictor_state: dict | None = None,
    overrides: dict | None = None,
) -> IJEPAConfig:
    overrides = dict(overrides or {})
    backbone = build_dino_vit_config(encoder_state, overrides=overrides)
    hidden_dim = int(
        overrides.get(
            "predictor_hidden_dim",
            predictor_state.get("layers.0.weight").shape[0]
            if predictor_state and "layers.0.weight" in predictor_state
            else backbone.embed_dim * 2,
        )
    )
    depth = int(overrides.get("predictor_depth", 2))
    return IJEPAConfig(
        image_size=backbone.image_size,
        patch_size=backbone.patch_size,
        in_chans=backbone.in_chans,
        embed_dim=backbone.embed_dim,
        depth=backbone.depth,
        num_heads=backbone.num_heads,
        mlp_ratio=backbone.mlp_ratio,
        qkv_bias=backbone.qkv_bias,
        predictor_hidden_dim=hidden_dim,
        predictor_depth=depth,
        mask_ratio=float(overrides.get("mask_ratio", 0.25)),
        target_block_height=overrides.get("target_block_height"),
        target_block_width=overrides.get("target_block_width"),
    )


class IJEPAPredictor:
    def __init__(self, embed_dim: int, hidden_dim: int, depth: int, max_patches: int) -> None:
        torch = require_torch()
        nn = torch.nn
        self.module = self._build_module(nn, embed_dim, hidden_dim, depth, max_patches)

    @staticmethod
    def _build_module(nn, embed_dim: int, hidden_dim: int, depth: int, max_patches: int):
        class _Predictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.position_embed = nn.Embedding(max_patches, embed_dim)
                self.layers = nn.ModuleList()
                in_dim = embed_dim
                for _ in range(max(depth - 1, 1)):
                    self.layers.append(nn.Linear(in_dim, hidden_dim))
                    in_dim = hidden_dim
                self.output = nn.Linear(in_dim, embed_dim)
                self.act = nn.GELU()

            def forward(self, context_tokens, target_indices):
                context_summary = context_tokens.mean(dim=1)
                positions = self.position_embed(target_indices.long())
                x = context_summary.unsqueeze(1) + positions
                for layer in self.layers:
                    x = self.act(layer(x))
                return self.output(x)

        return _Predictor()

    def load_pretrained(self, state_dict: dict):
        result = self.module.load_state_dict(state_dict, strict=False)
        return list(result.missing_keys), list(result.unexpected_keys)

    def __call__(self, context_tokens, target_indices):
        return self.module(context_tokens, target_indices)

    def eval(self):
        self.module.eval()
        return self


class IJEPAImageModel:
    def __init__(self, config: IJEPAConfig) -> None:
        self.config = config
        self.context_encoder = DinoVisionTransformer(config).eval()
        self.target_encoder = DinoVisionTransformer(config).eval()
        max_patches = (config.image_size // config.patch_size) ** 2
        self.predictor = IJEPAPredictor(
            embed_dim=config.embed_dim,
            hidden_dim=config.predictor_hidden_dim,
            depth=config.predictor_depth,
            max_patches=max_patches,
        ).eval()

    def eval(self):
        self.context_encoder.eval()
        self.target_encoder.eval()
        self.predictor.eval()
        return self

    def load_pretrained(self, encoder_state: dict, target_state: dict | None, predictor_state: dict):
        context_missing, context_unexpected = self.context_encoder.load_pretrained(encoder_state)
        target_missing, target_unexpected = self.target_encoder.load_pretrained(
            target_state or encoder_state
        )
        predictor_missing, predictor_unexpected = self.predictor.load_pretrained(predictor_state)
        return {
            "context_encoder": {
                "missing_keys": context_missing,
                "unexpected_keys": context_unexpected,
            },
            "target_encoder": {
                "missing_keys": target_missing,
                "unexpected_keys": target_unexpected,
            },
            "predictor": {
                "missing_keys": predictor_missing,
                "unexpected_keys": predictor_unexpected,
            },
        }

    def encode_context(self, x):
        return self.context_encoder.forward_features(x, return_all_tokens=True, return_attention=False)

    def encode_target(self, x):
        return self.target_encoder.forward_features(x, return_all_tokens=True, return_attention=False)

    def predict(self, context_tokens, target_indices):
        return self.predictor(context_tokens, target_indices)


def ijepa_config_asdict(config: IJEPAConfig) -> dict:
    return asdict(config)
