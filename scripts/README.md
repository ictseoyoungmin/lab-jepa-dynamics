# Scripts

The package exposes `jd` as the primary entry point.

Reserved script names:

- `extract_features.py`
- `compare_models.py`
- `render_report.py`
- `make_synthetic_dino_ckpt.py`
- `make_synthetic_ijepa_ckpt.py`
- `make_synthetic_vjepa_ckpt.py`
- `run_samples_regression.py`

Prefer routing logic through `src/jd/cli.py` and keeping standalone scripts thin.

`make_synthetic_dino_ckpt.py` is the current validation helper for the DINO frozen-checkpoint
path. It writes a synthetic checkpoint and sample tensor into
`artifacts/model_assets/synthetic_dino/`.

`make_synthetic_ijepa_ckpt.py` is the equivalent validation helper for the I-JEPA predictor
path. It writes a synthetic checkpoint and sample tensor into
`artifacts/model_assets/synthetic_ijepa/`.

`make_synthetic_vjepa_ckpt.py` is the equivalent validation helper for the V-JEPA predictor
path. It writes a synthetic checkpoint and sample video into
`artifacts/model_assets/synthetic_vjepa/`.

`run_samples_regression.py` is the reusable smoke/regression wrapper for `samples/images` and
`samples/videos`. It runs selected `jd.cli` extract/compare commands, then writes a dedicated
`outputs/samples_regression_<timestamp>/summary.json` plus per-step stdout/stderr logs.
