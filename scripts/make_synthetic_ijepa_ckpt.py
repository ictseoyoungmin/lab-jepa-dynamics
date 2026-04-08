from __future__ import annotations

from pathlib import Path

from jd.backbones import IJEPAImageModel
from jd.backbones.ijepa_vit import IJEPAConfig
from jd.utils.deps import require_torch


def main() -> None:
    torch = require_torch()
    output_dir = Path("artifacts/model_assets/synthetic_ijepa")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = IJEPAConfig()
    model = IJEPAImageModel(config).eval()

    checkpoint = {
        "encoder": model.context_encoder.module.state_dict(),
        "target_encoder": model.target_encoder.module.state_dict(),
        "predictor": model.predictor.module.state_dict(),
        "meta": {"source": "synthetic", "family": "ijepa"},
    }
    sample = torch.rand(1, config.in_chans, config.image_size, config.image_size)

    torch.save(checkpoint, output_dir / "synthetic_ijepa.ckpt")
    torch.save(sample, output_dir / "sample_input.pt")

    print(output_dir / "synthetic_ijepa.ckpt")
    print(output_dir / "sample_input.pt")


if __name__ == "__main__":
    main()
