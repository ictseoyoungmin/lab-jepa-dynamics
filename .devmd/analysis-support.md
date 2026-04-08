# Analysis Support

This note tracks which `analysis` modes are intentionally supported per adapter/checkpoint path.
For the current phase, `training` is intentionally out of scope rather than merely unimplemented.

## Current Rule

`jd extract` now performs an adapter-level preflight before loading sample media. Each run writes
an `analysis_support` map into `manifest.json`, and blocked runs should use the adapter's explicit
reason instead of a generic missing-tensor error.

## Current Support Matrix

- `dino`
  - `repr`: supported
  - `predictor`: blocked
  - `training`: blocked, out of current scope
- `ijepa`
  - `repr`: supported
  - `predictor`: supported
  - `training`: blocked, out of current scope
- `vjepa`
  - `repr`: supported
  - `predictor`: supported
  - `training`: blocked, out of current scope
- `vjepa2`
  - `repr`: supported
  - `predictor`: supported
  - `training`: blocked, out of current scope
- `vjepa2official`
  - `repr`: supported
  - `predictor`: supported when `predictor_output_dim == embed_dim`
  - `training`: blocked, out of current scope
- `vjepa21`
  - `repr`: supported
  - `predictor`: blocked because the official distillation checkpoint emits `1664`-dim predictor
    outputs while available encoder target tokens are `1024`-dimensional
  - `training`: blocked, out of current scope

## Resume Note

If a future checkpoint exposes compatible teacher/distillation targets for `V-JEPA 2.1`, the
instance-level `analysis_support()` override in `src/jd/adapters/vjepa2_official.py` is the place
to relax the predictor block.
