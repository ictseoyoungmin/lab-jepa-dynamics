from __future__ import annotations

from pathlib import Path

from jd.backbones import VJEPAImageModel
from jd.backbones.vjepa_vit import VJEPAConfig
from jd.utils.deps import require_torch


def main() -> None:
    torch = require_torch()
    output_dir = Path("artifacts/model_assets/synthetic_vjepa")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = VJEPAConfig()
    model = VJEPAImageModel(config).eval()

    checkpoint = {
        "encoder": model.encoder.module.state_dict(),
        "target_encoder": model.target_encoder.module.state_dict(),
        "predictor": model.predictor.module.state_dict(),
        "meta": {"source": "synthetic", "family": "vjepa"},
    }
    sample = torch.rand(
        1, config.num_frames, config.in_chans, config.image_size, config.image_size
    )

    torch.save(checkpoint, output_dir / "synthetic_vjepa.ckpt")
    torch.save(sample, output_dir / "sample_video.pt")

    print(output_dir / "synthetic_vjepa.ckpt")
    print(output_dir / "sample_video.pt")


if __name__ == "__main__":
    main()
