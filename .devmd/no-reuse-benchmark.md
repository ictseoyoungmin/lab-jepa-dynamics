# No-Reuse Benchmark Notes

## Goal

Add an apples-to-apples timing baseline for sweep runners without throwing away the current
prepared-resource path.

## CLI Surface

Both sweep commands now accept:

- `--no-reuse`
  disables preloaded adapter/sample reuse for the primary run
- `--benchmark-no-reuse`
  keeps the normal reused sweep as the primary run, then executes an additional no-reuse
  baseline under `benchmark_runs/`

## Metadata Contract

Parent sweep metadata may now include:

- `reuse_status`
  now includes `reuse_requested` and `preload_skipped`
- `benchmark`
  summary of the no-reuse baseline
- `benchmark_runs`
  child run rows for the baseline sweep

The benchmark summary intentionally separates:

- total wall time
  includes preload cost in the primary run
- child wall time
  compares just the per-child execution path

This matters because short sweeps can show:

- `faster_mode_total = no_reuse`
- `faster_mode_child = primary_reuse`

if one-time preload cost dominates a tiny sweep.

## Report Rendering

Sweep parent reports now render:

- `No-Reuse Benchmark`
- `Benchmark Runs`

The report links benchmark child reports exactly like the main sweep table.

## Verified Runs

- `outputs\ijepa_mask_sweep_20260404_020607_335576`
  `samples/images` benchmark validation with ratios `0.1 0.2`
- `outputs\vjepa_temporal_sweep_20260404_020634_716068`
  `samples/videos` benchmark validation with horizons `1 2`
- `outputs\ijepa_mask_sweep_20260404_021011_296540`
  direct `--no-reuse` validation with benchmark request correctly reports `status = skipped`
  for the extra baseline

## Follow-Up

- preview/uncertainty/mask thumbnail switching is still open
- a visual timing chart would make `total` vs `child-only` differences easier to read
