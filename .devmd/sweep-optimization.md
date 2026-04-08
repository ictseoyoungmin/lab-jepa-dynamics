# Sweep Optimization Notes

## Goal

Reduce repeated setup cost in `jd sweep-mask` and `jd temporal` by reusing:

- a preloaded adapter
- a decoded / resized sample tensor

across child extract runs when the checkpoint and sample stay fixed.

## Current Design

The reusable path is implemented in three pieces:

1. `ModelAdapter.with_config(...)`
   returns a shallow adapter clone that shares the same loaded model but carries per-run
   config overrides like `mask_ratio` or `temporal_mask_frames`.

2. `load_adapter_for_extract(...)`
   builds one adapter instance up front from the resolved checkpoint and base config.

3. `load_extract_inputs(...)`
   resolves and decodes the sample only once, including video decoding and resizing.

`execute_extract(...)` now accepts:

- `prepared_adapter`
- `prepared_sample_path`
- `prepared_inputs`
- `execution_context`

If those are provided, it skips adapter construction and sample loading for the child run.

## Sweep Runner Behavior

Both sweep runners now try a preload step before entering the child loop.

If preload succeeds:

- parent metadata records `reuse_status.adapter_reused = true`
- parent metadata records `reuse_status.sample_reused = true`
- parent metadata records:
  - `timing.total_wall_time_seconds`
  - `timing.child_wall_time_seconds_mean`
  - `reuse_benefit.adapter_loads_avoided`
  - `reuse_benefit.sample_loads_avoided`
- child metadata records:
  - `execution_context.reused_adapter = true`
  - `execution_context.reused_sample = true`
  - `execution_context.sweep_parent_run = ...`

If preload fails:

- parent metadata stores `reuse_status.preload_error`
- the runners fall back to the old per-child `execute_extract(...)` path
- child runs still complete or block independently

## Important Constraint

This reuse path assumes sweep overrides change analysis behavior, not model architecture.

Current safe cases:

- `I-JEPA` mask ratio sweeps
- `V-JEPA` temporal mask sweeps
- `V-JEPA2` temporal mask sweeps

It should not be used blindly for overrides that change shape-sensitive model structure.

## Verified Runs

- `outputs\ijepa_mask_sweep_20260403_162324_070933`
  parent metadata shows adapter/sample reuse
- `outputs\ijepa_mask_sweep_20260403_162324_070933\runs\ijepa_predictor_mask_0p1_20260403_162336_417306`
  child metadata shows `execution_context.reused_adapter = true`
- `outputs\vjepa_temporal_sweep_20260403_162324_042838`
  parent metadata shows adapter/sample reuse
- `outputs\vjepa_temporal_sweep_20260403_162324_042838\runs\vjepa_predictor_horizon_1_20260403_162336_611095`
  child metadata shows `execution_context.reused_adapter = true`
- `outputs\ijepa_mask_sweep_20260404_000118_860452\report.html`
  parent report shows `Sweep Timing`, `Reuse Benefit`, and per-child wall time
- `outputs\vjepa_temporal_sweep_20260404_000118_860452\report.html`
  parent report shows `Sweep Timing`, `Reuse Benefit`, and per-child wall time
- `outputs\ijepa_mask_sweep_20260404_000118_860452\report.html`
  parent report also shows clickable child preview thumbnails
- `outputs\vjepa_temporal_sweep_20260404_000118_860452\report.html`
  parent report also shows clickable child preview thumbnails

## Next Follow-Up

- a true no-reuse benchmark mode now exists through `--benchmark-no-reuse`
- `--no-reuse` is also available when the primary run itself should skip preload reuse
- benchmark summaries now report both end-to-end and child-only timing deltas because one-time
  preload cost can dominate short sweeps
- if needed, add preview-selection controls instead of a single preferred thumbnail
- consider extending the same prepared-resource path to batched dataset extraction later
