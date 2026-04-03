from __future__ import annotations

from dataclasses import asdict, dataclass

from jd.backbones.dino_vit import DinoViTConfig, DinoVisionTransformer, build_dino_vit_config
from jd.utils.deps import require_torch


@dataclass(frozen=True, slots=True)
class VJEPAConfig(DinoViTConfig):
    predictor_hidden_dim: int = 768
    predictor_depth: int = 2
    num_frames: int = 4
    temporal_mask_frames: int = 1


def build_vjepa_config(
    encoder_state: dict,
    predictor_state: dict | None = None,
    overrides: dict | None = None,
) -> VJEPAConfig:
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
    return VJEPAConfig(
        image_size=backbone.image_size,
        patch_size=backbone.patch_size,
        in_chans=backbone.in_chans,
        embed_dim=backbone.embed_dim,
        depth=backbone.depth,
        num_heads=backbone.num_heads,
        mlp_ratio=backbone.mlp_ratio,
        qkv_bias=backbone.qkv_bias,
        predictor_hidden_dim=hidden_dim,
        predictor_depth=int(overrides.get("predictor_depth", 2)),
        num_frames=int(overrides.get("num_frames", 4)),
        temporal_mask_frames=int(overrides.get("temporal_mask_frames", 1)),
    )


class VJEPAPredictor:
    def __init__(self, embed_dim: int, hidden_dim: int, depth: int, max_tokens: int) -> None:
        torch = require_torch()
        nn = torch.nn
        self.module = self._build_module(nn, embed_dim, hidden_dim, depth, max_tokens)

    @staticmethod
    def _build_module(nn, embed_dim: int, hidden_dim: int, depth: int, max_tokens: int):
        class _Predictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.position_embed = nn.Embedding(max_tokens, embed_dim)
                self.layers = nn.ModuleList()
                in_dim = embed_dim
                for _ in range(max(depth - 1, 1)):
                    self.layers.append(nn.Linear(in_dim, hidden_dim))
                    in_dim = hidden_dim
                self.output = nn.Linear(in_dim, embed_dim)
                self.act = nn.GELU()

            def forward(self, context_tokens, target_positions):
                summary = context_tokens.mean(dim=1)
                positions = self.position_embed(target_positions.long())
                x = summary.unsqueeze(1) + positions
                for layer in self.layers:
                    x = self.act(layer(x))
                return self.output(x)

        return _Predictor()

    def load_pretrained(self, state_dict: dict):
        result = self.module.load_state_dict(state_dict, strict=False)
        return list(result.missing_keys), list(result.unexpected_keys)

    def __call__(self, context_tokens, target_positions):
        return self.module(context_tokens, target_positions)

    def eval(self):
        self.module.eval()
        return self


class VJEPAImageModel:
    def __init__(self, config: VJEPAConfig) -> None:
        self.config = config
        self.encoder = DinoVisionTransformer(config).eval()
        self.target_encoder = DinoVisionTransformer(config).eval()
        patch_count = (config.image_size // config.patch_size) ** 2
        self.predictor = VJEPAPredictor(
            embed_dim=config.embed_dim,
            hidden_dim=config.predictor_hidden_dim,
            depth=config.predictor_depth,
            max_tokens=patch_count * config.num_frames,
        ).eval()

    def eval(self):
        self.encoder.eval()
        self.target_encoder.eval()
        self.predictor.eval()
        return self

    def load_pretrained(self, encoder_state: dict, target_state: dict | None, predictor_state: dict):
        encoder_missing, encoder_unexpected = self.encoder.load_pretrained(encoder_state)
        target_missing, target_unexpected = self.target_encoder.load_pretrained(
            target_state or encoder_state
        )
        predictor_missing, predictor_unexpected = self.predictor.load_pretrained(predictor_state)
        return {
            "encoder": {"missing_keys": encoder_missing, "unexpected_keys": encoder_unexpected},
            "target_encoder": {
                "missing_keys": target_missing,
                "unexpected_keys": target_unexpected,
            },
            "predictor": {
                "missing_keys": predictor_missing,
                "unexpected_keys": predictor_unexpected,
            },
        }

    def encode_frames(self, video):
        torch = require_torch()
        batch_size, frames, channels, height, width = video.shape
        flattened = video.reshape(batch_size * frames, channels, height, width)
        outputs = self.encoder.forward_features(flattened, return_all_tokens=True, return_attention=False)
        return self._reshape_outputs(outputs, batch_size, frames, torch)

    def encode_target_frames(self, video):
        torch = require_torch()
        batch_size, frames, channels, height, width = video.shape
        flattened = video.reshape(batch_size * frames, channels, height, width)
        outputs = self.target_encoder.forward_features(
            flattened, return_all_tokens=True, return_attention=False
        )
        return self._reshape_outputs(outputs, batch_size, frames, torch)

    def predict(self, context_tokens, target_positions):
        return self.predictor(context_tokens, target_positions)

    @staticmethod
    def _reshape_outputs(outputs, batch_size: int, frames: int, torch):
        tokens = outputs["tokens"].reshape(batch_size, frames, outputs["tokens"].shape[1], -1)
        patch_tokens = outputs["patch_tokens"].reshape(
            batch_size, frames, outputs["patch_tokens"].shape[1], -1
        )
        layer_tokens = [
            layer.reshape(batch_size, frames, layer.shape[1], -1) for layer in outputs["layer_tokens"]
        ]
        return {"tokens": tokens, "patch_tokens": patch_tokens, "layer_tokens": layer_tokens}


def vjepa_config_asdict(config: VJEPAConfig) -> dict:
    return asdict(config)
