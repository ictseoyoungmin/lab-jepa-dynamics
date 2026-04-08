# Samples Regression Script

The workspace now includes a thin regression wrapper:

- `scripts/run_samples_regression.py`

It does not reimplement runner logic. It shells into `python -m jd.cli ...` and records:

- step command
- expected vs actual status
- run directory
- elapsed seconds
- step `stdout` / `stderr` logs
- aggregate `summary.json` and `summary.md`

## Output Layout

Each invocation writes a dedicated root under `outputs/`:

- `outputs/samples_regression_<timestamp>/summary.json`
- `outputs/samples_regression_<timestamp>/summary.md`
- `outputs/samples_regression_<timestamp>/logs/*.stdout.txt`
- `outputs/samples_regression_<timestamp>/logs/*.stderr.txt`
- `outputs/samples_regression_<timestamp>/runs/*`

`outputs/` remains disposable. The script only uses persistent checkpoints from
`artifacts/model_assets/`.

## Supported Suites

- `quick`
  - synthetic DINO repr on `samples/images`
  - synthetic I-JEPA predictor on `samples/images`
  - synthetic V-JEPA predictor on `samples/videos`
  - official `V-JEPA 2.1` predictor guard check on `samples/videos`
  - Hugging Face `V-JEPA 2` repr on `samples/videos`
  - official `V-JEPA 2.1` repr on `samples/videos`
  - `V-JEPA 2` vs `V-JEPA 2.1` repr compare
- `compare`
  - mixed-resolution I-JEPA predictor compare
  - mixed-resolution V-JEPA predictor compare
  - mixed-resolution `V-JEPA 2` vs `V-JEPA 2.1` repr compare
- `full`
  - union of `quick` and `compare`

## Verified Commands

```powershell
& '.\.venv\Scripts\python.exe' scripts\run_samples_regression.py --suite quick
& '.\.venv\Scripts\python.exe' scripts\run_samples_regression.py --suite compare
```

Validated outputs:

- `outputs\samples_regression_20260404_202932_120911`
  - `suite = quick`
  - `passed = 7`
  - `failed = 0`
- `outputs\samples_regression_20260404_203835_356907`
  - `suite = compare`
  - `passed = 9`
  - `failed = 0`

## Resume Note

If future steps add more sample validations, keep this script as the main reusable entrypoint
instead of appending more ad hoc command blocks to `verification.md`.
