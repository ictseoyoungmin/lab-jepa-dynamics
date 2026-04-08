# Next Steps

## Scope Guardrail

This project is currently a frozen-checkpoint analysis toolkit.

- in scope:
  checkpoint loading, feature extraction, predictive extraction, sweeps, overlays, compare reports,
  and sample-based regression
- out of scope for now:
  training-time hooks, EMA/log integration, optimizer-state analysis, training dashboards

## Current State

Already stable enough to build on:

- `DINO` repr extraction with attention and rollout overlays
- `I-JEPA` predictor extraction and mask sweeps
- `V-JEPA` predictor extraction and temporal sweeps
- mixed-resolution image/video compare
- `V-JEPA 2` HF baseline vs `V-JEPA 2.1` official-repo repr compare
- reusable `samples/` regression suites

## Priority Order

### Priority 1

Multi-sample analysis instead of single-sample-only execution.

Why first:

- current reports are rich, but they still explain one selected sample at a time
- research value increases sharply once the toolkit can surface top unstable or top uncertain samples
- many README promises such as "top failure cases" really need dataset iteration

Target outcome:

- iterate over a directory or manifest of samples
- write per-sample extract outputs
- emit aggregate summary tables
- rank top uncertain masks, top unstable videos, top residual samples

### Priority 2

Representation trajectory and token geometry views.

Why next:

- the project framing emphasizes representation dynamics, but current geometry output is still mostly
  scalar metrics and token-norm maps
- the most obvious missing "core feature" is a real layer trajectory view

Target outcome:

- PCA projection per layer
- cumulative layer distance / norm-drift trajectory
- token covariance spectrum view
- effective-rank / anisotropy progression by layer
- image/video token geometry figures directly embedded in `report.html`

### Priority 3

Decide the `V-JEPA 2.1` predictor path.

Why not first:

- this is strategically important, but it is blocked by a modeling decision rather than a missing
  implementation detail
- the current official checkpoint exposes a real `1664 vs 1024` target mismatch

Decision options:

1. keep predictor compare blocked until a compatible teacher/target path exists
2. explicitly define and document a distillation-space surrogate

Target outcome:

- one project policy
- matching adapter/report behavior
- no ambiguity in docs or compare expectations

### Priority 4

Report and regression polish.

Target outcome:

- preview-selection controls in sweep parents
- step filtering / cached rerun behavior in `run_samples_regression.py`
- small regression profiles such as `image-only`, `video-only`, `vjepa2-only`
- tighter summary sections in compare reports

## Deferred Work

Not part of the current active build plan:

- training log integration
- EMA drift and optimizer/update metrics
- live training dashboards
- web apps as a primary delivery surface

These can return later, but they should not shape the next implementation passes.
