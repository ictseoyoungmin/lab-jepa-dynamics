from __future__ import annotations

from pathlib import Path

from jd.backbones import DinoVisionTransformer
from jd.backbones.dino_vit import DinoViTConfig
from jd.utils.deps import require_torch


def main() -> None:
    torch = require_torch()
    output_dir = Path("artifacts/model_assets/synthetic_dino")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = DinoViTConfig()
    model = DinoVisionTransformer(config).eval()

    checkpoint = {
        "teacher": model.module.state_dict(),
        "meta": {"source": "synthetic", "family": "dino"},
    }
    sample = torch.rand(1, config.in_chans, config.image_size, config.image_size)

    torch.save(checkpoint, output_dir / "synthetic_dino_teacher.ckpt")
    torch.save(sample, output_dir / "sample_input.pt")

    print(output_dir / "synthetic_dino_teacher.ckpt")
    print(output_dir / "sample_input.pt")


if __name__ == "__main__":
    main()
