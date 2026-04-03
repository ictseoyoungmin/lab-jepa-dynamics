from __future__ import annotations

import math
from dataclasses import dataclass

from jd.utils.deps import require_torch


@dataclass(frozen=True, slots=True)
class BlockMask:
    top: int
    left: int
    height: int
    width: int

    @property
    def area(self) -> int:
        return self.height * self.width


def build_center_block_mask(
    grid_height: int,
    grid_width: int,
    mask_ratio: float,
    block_height: int | None = None,
    block_width: int | None = None,
):
    torch = require_torch()
    total = grid_height * grid_width
    target_area = max(1, min(total, int(round(total * mask_ratio))))
    if block_height is None or block_width is None:
        block_height = max(1, min(grid_height, int(round(math.sqrt(target_area)))))
        block_width = max(1, min(grid_width, int(math.ceil(target_area / block_height))))
        while block_height * block_width < target_area and block_width < grid_width:
            block_width += 1
    block_height = min(grid_height, max(1, int(block_height)))
    block_width = min(grid_width, max(1, int(block_width)))
    top = max(0, (grid_height - block_height) // 2)
    left = max(0, (grid_width - block_width) // 2)
    mask = torch.zeros((grid_height, grid_width), dtype=torch.bool)
    mask[top : top + block_height, left : left + block_width] = True
    return mask


def mask_indices_from_map(mask_map):
    torch = require_torch()
    flat = mask_map.reshape(-1)
    return torch.nonzero(flat, as_tuple=False).squeeze(-1)


def apply_patch_mask(inputs, mask_map, patch_size: int, fill_value: float = 0.0):
    masked = inputs.clone()
    grid_height, grid_width = mask_map.shape[-2], mask_map.shape[-1]
    for row in range(grid_height):
        for col in range(grid_width):
            if bool(mask_map[row, col]):
                top = row * patch_size
                left = col * patch_size
                masked[:, :, top : top + patch_size, left : left + patch_size] = fill_value
    return masked


def scatter_patch_scores(mask_map, patch_indices, patch_scores):
    torch = require_torch()
    grid = torch.zeros(mask_map.shape, dtype=patch_scores.dtype)
    if patch_indices.numel() == 0:
        return grid
    flat = grid.reshape(-1)
    flat[patch_indices.long()] = patch_scores
    return grid
