# V-JEPA 2 Official Notes

## Goal

Compare `V-JEPA 2` and `V-JEPA 2.1` on the same `ViT-L/16` sample path while keeping the official
`facebookresearch/vjepa2` code as the primary implementation reference for `2.1`.

## Current State

- `src/jd/utils/official_vjepa2.py` now loads official-repo bundles from `.github/vjepa2`
  with `mmap=True` to reduce checkpoint load pressure on this Windows CPU host.
- `src/jd/adapters/vjepa2_official.py` provides:
  - `vjepa2official`
  - `vjepa21`
- The official adapter path now supports `predictor` for `vjepa2official`.
- `vjepa21` still blocks `predictor` because its distillation checkpoint projects predictor outputs
  into a teacher space that does not match the available encoder token dimension.
- `V-JEPA 2.1` official `ViT-L/16` extraction is validated.
- `V-JEPA 2` should use the Hugging Face checkpoint path for now because the GitHub-hosted
  `vitl.pt` path is currently unreliable in this workspace.

## Verified Commands

Official `V-JEPA 2.1` repr extract:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa21 `
  --model-config configs\model\vjepa21.yaml `
  --ckpt artifacts\model_assets\official_vjepa2\vjepa2_1_vitl_dist_vitG_384.pt `
  --data samples\videos `
  --analysis repr
```

Current `V-JEPA 2` baseline from Hugging Face:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa2 `
  --ckpt facebook/vjepa2-vitl-fpc64-256 `
  --data samples\videos `
  --analysis repr
```

Cross-run compare:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa21 `
  --suite repr `
  --run-a outputs\vjepa2_repr_20260404_043710_561622 `
  --run-b outputs\vjepa21_repr_20260404_043120_164470
```

## Verified Outputs

- `outputs\vjepa21_repr_20260404_043120_164470`
  official `V-JEPA 2.1` repr extract on `samples\videos\1000001212.mp4`
- `outputs\vjepa2_repr_20260404_043710_561622`
  Hugging Face `V-JEPA 2` repr extract on the same sample
- `outputs\vjepa2_vs_vjepa21_repr_20260404_043930_405387`
  first `V-JEPA 2` vs `V-JEPA 2.1` repr compare report
- `outputs\vjepa2_vs_vjepa21_repr_20260404_050654_081041`
  mixed-resolution repr compare report with shared-grid overlay artifacts
- `outputs\vjepa2_vs_vjepa21_repr_20260404_052108_980326`
  mixed-resolution repr compare report with layout, normalized, and shared-layer summaries
- `outputs\vjepa2_vs_vjepa21_repr_20260404_053307_506400`
  mixed-resolution repr compare report with early/mid/late temporal band summaries

## Key Metrics From The First Compare

- `token_count`: `1792 -> 4032`
- `effective_rank`: `542.40 -> 520.93`
- `anisotropy`: `0.2904 -> 0.3269`
- `first_last_linear_cka`: `0.1923 -> 0.7049`

Interpretation for now:

- The higher token count is expected because the validated `2.1` run uses `384` resolution while the
  `2` baseline uses `256`.
- The `2.1` run shows lower effective rank but much higher first-last CKA on this sample.
- This is the current intended comparison path:
  `Hugging Face V-JEPA 2` vs `official-repo V-JEPA 2.1`.
- Mixed-resolution compare now uses a shared render config and resampled token-norm grids, so
  `256 vs 384` no longer degrades to scalar-only output.
- The compare report now also exposes:
  `visible_fraction`, `effective_rank_per_1k_tokens`, and shared-layer delta tables.
- The compare report now also exposes early/mid/late band summaries for both context deltas and
  shared-layer deltas.

## Known Issues

- `artifacts\model_assets\official_vjepa2\vitl.pt` currently fails with:
  `PytorchStreamReader failed reading zip archive: failed finding central directory`
- `V-JEPA 2.1` predictor outputs are `1664`-dimensional while the available encoder targets are
  `1024`-dimensional, so JEPA-style predictor residuals are not supported from this checkpoint.
- `vjepa2official` still exists for compatibility work, but it is not the primary validation path.

## Next Resume Point

1. Keep `V-JEPA 2` on the Hugging Face checkpoint path.
2. Reuse the now-validated shared-grid predictor compare path from `compare.py`.
3. Decide whether `V-JEPA 2.1` predictor work should target a distillation-space surrogate or wait
   for a checkpoint path that exposes compatible prediction targets.
4. Leave `vjepa2official` and GitHub `vitl.pt` recovery as a lower-priority compatibility track.
