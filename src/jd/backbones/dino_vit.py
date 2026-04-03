from __future__ import annotations

import math
from dataclasses import dataclass

from jd.utils.deps import require_torch


@dataclass(frozen=True, slots=True)
class DinoViTConfig:
    image_size: int = 224
    patch_size: int = 16
    in_chans: int = 3
    embed_dim: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    qkv_bias: bool = True


def build_dino_vit_config(state_dict: dict, overrides: dict | None = None) -> DinoViTConfig:
    overrides = dict(overrides or {})
    patch_weight = state_dict["patch_embed.proj.weight"]
    patch_size = int(overrides.get("patch_size", patch_weight.shape[-1]))
    in_chans = int(overrides.get("in_chans", patch_weight.shape[1]))
    embed_dim = int(overrides.get("embed_dim", state_dict["cls_token"].shape[-1]))
    depth = int(
        overrides.get(
            "depth",
            len(
                {
                    int(key.split(".")[1])
                    for key in state_dict
                    if key.startswith("blocks.") and key.endswith(".norm1.weight")
                }
            ),
        )
    )
    num_patches = int(state_dict["pos_embed"].shape[1] - 1)
    grid_size = int(math.sqrt(num_patches))
    image_size = int(overrides.get("image_size", grid_size * patch_size))
    fc1_out = state_dict["blocks.0.mlp.fc1.weight"].shape[0]
    mlp_ratio = float(overrides.get("mlp_ratio", fc1_out / embed_dim))
    num_heads = int(overrides.get("num_heads", _infer_num_heads(embed_dim)))
    qkv_bias = bool(overrides.get("qkv_bias", "blocks.0.attn.qkv.bias" in state_dict))
    return DinoViTConfig(
        image_size=image_size,
        patch_size=patch_size,
        in_chans=in_chans,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        qkv_bias=qkv_bias,
    )


def _infer_num_heads(embed_dim: int) -> int:
    if embed_dim == 192:
        return 3
    if embed_dim == 384:
        return 6
    if embed_dim == 768:
        return 12
    return max(embed_dim // 64, 1)


class PatchEmbed:
    def __init__(self, image_size: int, patch_size: int, in_chans: int, embed_dim: int) -> None:
        torch = require_torch()
        nn = torch.nn
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def __call__(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


def _make_patch_embed(image_size: int, patch_size: int, in_chans: int, embed_dim: int):
    torch = require_torch()
    nn = torch.nn

    class _PatchEmbedModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.image_size = image_size
            self.patch_size = patch_size
            self.grid_size = image_size // patch_size
            self.num_patches = self.grid_size * self.grid_size
            self.proj = nn.Conv2d(
                in_channels=in_chans,
                out_channels=embed_dim,
                kernel_size=patch_size,
                stride=patch_size,
            )

        def forward(self, x):
            x = self.proj(x)
            return x.flatten(2).transpose(1, 2)

    return _PatchEmbedModule()


class DinoMLP:
    def __init__(self, embed_dim: int, mlp_ratio: float) -> None:
        torch = require_torch()
        nn = torch.nn
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def __call__(self, x):
        x = self.fc1(x)
        x = self.act(x)
        return self.fc2(x)


def _make_mlp(embed_dim: int, mlp_ratio: float):
    torch = require_torch()
    nn = torch.nn

    class _MLPModule(nn.Module):
        def __init__(self):
            super().__init__()
            hidden_dim = int(embed_dim * mlp_ratio)
            self.fc1 = nn.Linear(embed_dim, hidden_dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden_dim, embed_dim)

        def forward(self, x):
            x = self.fc1(x)
            x = self.act(x)
            return self.fc2(x)

    return _MLPModule()


def _make_attention(embed_dim: int, num_heads: int, qkv_bias: bool):
    torch = require_torch()
    nn = torch.nn

    class _AttentionModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.scale = self.head_dim ** -0.5
            self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
            self.proj = nn.Linear(embed_dim, embed_dim)

        def forward(self, x):
            batch_size, token_count, dim = x.shape
            qkv = self.qkv(x)
            qkv = qkv.reshape(batch_size, token_count, 3, self.num_heads, dim // self.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attention = (q @ k.transpose(-2, -1)) * self.scale
            attention = attention.softmax(dim=-1)
            out = attention @ v
            out = out.transpose(1, 2).reshape(batch_size, token_count, dim)
            out = self.proj(out)
            return out, attention

    return _AttentionModule()


def _make_block(embed_dim: int, num_heads: int, mlp_ratio: float, qkv_bias: bool):
    torch = require_torch()
    nn = torch.nn

    class _BlockModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(embed_dim)
            self.attn = _make_attention(embed_dim, num_heads, qkv_bias)
            self.norm2 = nn.LayerNorm(embed_dim)
            self.mlp = _make_mlp(embed_dim, mlp_ratio)

        def forward(self, x):
            attn_out, attention = self.attn(self.norm1(x))
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x, attention

    return _BlockModule()


def _named_block_indices(state_dict: dict) -> list[int]:
    indices = {
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith("blocks.") and len(key.split(".")) > 2
    }
    return sorted(indices)


class DinoVisionTransformer:
    def __init__(self, config: DinoViTConfig) -> None:
        torch = require_torch()
        nn = torch.nn
        self.config = config
        self.module = self._build_module(nn, torch, config)

    @staticmethod
    def _build_module(nn, torch, config: DinoViTConfig):
        class _DinoVisionTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_dim = config.embed_dim
                self.patch_embed = _make_patch_embed(
                    config.image_size,
                    config.patch_size,
                    config.in_chans,
                    config.embed_dim,
                )
                self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
                self.pos_embed = nn.Parameter(
                    torch.zeros(1, self.patch_embed.num_patches + 1, config.embed_dim)
                )
                self.blocks = nn.ModuleList(
                    [
                        _make_block(
                            config.embed_dim,
                            config.num_heads,
                            config.mlp_ratio,
                            config.qkv_bias,
                        )
                        for _ in range(config.depth)
                    ]
                )
                self.norm = nn.LayerNorm(config.embed_dim)
                self.patch_size = config.patch_size
                self.image_size = config.image_size

            def interpolate_pos_encoding(self, x, width: int, height: int):
                patch_count = x.shape[1] - 1
                reference_patch_count = self.pos_embed.shape[1] - 1
                if patch_count == reference_patch_count and width == height == self.image_size:
                    return self.pos_embed

                torch_local = require_torch()
                class_pos_embed = self.pos_embed[:, :1]
                patch_pos_embed = self.pos_embed[:, 1:]
                dim = x.shape[-1]
                reference_grid = int(math.sqrt(reference_patch_count))
                width_grid = width // self.patch_size
                height_grid = height // self.patch_size
                patch_pos_embed = patch_pos_embed.reshape(1, reference_grid, reference_grid, dim)
                patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)
                patch_pos_embed = torch_local.nn.functional.interpolate(
                    patch_pos_embed,
                    size=(height_grid, width_grid),
                    mode="bicubic",
                    align_corners=False,
                )
                patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(
                    1, height_grid * width_grid, dim
                )
                return torch_local.cat((class_pos_embed, patch_pos_embed), dim=1)

            def forward_features(self, x, return_all_tokens: bool = True, return_attention: bool = True):
                batch_size, _, height, width = x.shape
                x = self.patch_embed(x)
                cls_tokens = self.cls_token.expand(batch_size, -1, -1)
                x = torch.cat((cls_tokens, x), dim=1)
                x = x + self.interpolate_pos_encoding(x, width=width, height=height)

                layer_tokens = []
                attentions = []
                for block in self.blocks:
                    x, attention = block(x)
                    if return_all_tokens:
                        layer_tokens.append(x)
                    if return_attention:
                        attentions.append(attention)

                x = self.norm(x)
                return {
                    "tokens": x,
                    "cls": x[:, 0],
                    "patch_tokens": x[:, 1:],
                    "layer_tokens": layer_tokens,
                    "attentions": attentions,
                }

            def forward(self, x):
                outputs = self.forward_features(x)
                return outputs["cls"]

        return _DinoVisionTransformer()

    def eval(self):
        self.module.eval()
        return self

    def load_pretrained(self, state_dict: dict):
        result = self.module.load_state_dict(state_dict, strict=False)
        return list(result.missing_keys), list(result.unexpected_keys)

    def forward_features(self, x, return_all_tokens: bool = True, return_attention: bool = True):
        return self.module.forward_features(
            x,
            return_all_tokens=return_all_tokens,
            return_attention=return_attention,
        )

    def __call__(self, x):
        return self.module(x)

