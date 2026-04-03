# Scripts

The package exposes `jd` as the primary entry point.

Reserved script names:

- `extract_features.py`
- `compare_models.py`
- `render_report.py`
- `make_synthetic_dino_ckpt.py`
- `make_synthetic_ijepa_ckpt.py`
- `make_synthetic_vjepa_ckpt.py`

Prefer routing logic through `src/jd/cli.py` and keeping standalone scripts thin.

`make_synthetic_dino_ckpt.py` is the current validation helper for the DINO frozen-checkpoint
path. It writes a synthetic checkpoint and sample tensor into `outputs/synthetic_dino/`.

`make_synthetic_ijepa_ckpt.py` is the equivalent validation helper for the I-JEPA predictor
path. It writes a synthetic checkpoint and sample tensor into `outputs/synthetic_ijepa/`.

`make_synthetic_vjepa_ckpt.py` is the equivalent validation helper for the V-JEPA predictor
path. It writes a synthetic checkpoint and sample video into `outputs/synthetic_vjepa/`.
