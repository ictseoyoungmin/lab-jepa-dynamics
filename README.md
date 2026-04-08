# JEPA-Dynamics

JEPA-Dynamics is a unified analysis toolkit for representation, prediction, and temporal
dynamics in self-supervised visual models.

Supports DINO, I-JEPA, and V-JEPA through a common instrumentation API.

## What "Dynamics" Means

JEPA-Dynamics was originally framed around three analysis layers, but the current implementation
focuses on the first two:

1. Representation dynamics
   Tracks how features move across layers, tokens, and frames.
   Initial metrics:
   `token norm`, `feature norm drift`, `singular value spectrum`, `effective rank`,
   `anisotropy`, `collapse score`, `cosine similarity trajectory`, `CKA`, `SVCCA`,
   `PWCCA`, `patch affinity`, `temporal velocity`, `temporal acceleration`.

2. Predictive dynamics
   Measures how stably the model predicts unobserved content.
   Initial metrics:
   `predictor residual`, `mask size vs error`, `context ratio vs uncertainty`,
   `spatial uncertainty`, `temporal horizon vs fidelity`, `short/mid-term consistency`.

3. Optimization and teacher dynamics
   Reserved as a future extension.
   This repository is not currently pursuing training-time instrumentation or log analysis.

This split keeps DINO and JEPA-family models on one dashboard without forcing a false
equivalence between self-distillation and latent prediction.

## Scope

Phase 1 support:

- Image: `DINO (legacy)`, `I-JEPA`
- Video: `V-JEPA`

Phase 2 support:

- `DINOv2`
- `V-JEPA 2 / 2.1`

The first phase is enough to compare teacher-driven invariance against latent prediction.
The second phase extends the same framework toward dense predictive dynamics.

## Design Principles

1. Analysis overlay, not a training framework
   Keep official model implementations as intact as possible.
   JEPA-Dynamics plugs in with three components:
   `checkpoint loader`, `forward hook registry`, `event logger`.

2. The common API is defined around observation units, not model classes
   Core adapter methods:
   `encode_context`, `encode_target`, `predict_target`, `get_layer_tokens`,
   `get_attention`, `get_teacher_outputs`, `get_temporal_tokens`.

3. Every run leaves behind tensors, metadata, and a report
   Recommended outputs:
   `.pt` or `.npy` tensors, `.json` metadata, `.parquet` metrics, `.html` reports.

## Current Focus

The active scope is frozen-checkpoint analysis, not training instrumentation.

- in scope:
  `repr` extraction, `predictor` extraction, sweeps, overlays, compare reports, sample-based regression
- deferred:
  `training` analysis, EMA/log integration, live training dashboards

## Attention and Attribution Overlay

The visualization layer should avoid the term `gaze`. The toolkit uses three overlay modes:

- Attention mode
  Best fit for DINO-style ViTs: raw self-attention, CLS-to-patch attention, rollout.
- Predictive evidence mode
  Best fit for I-JEPA and V-JEPA: context ablation or occlusion sensitivity maps.
- Residual and uncertainty mode
  Best fit for JEPA-family analysis: prediction residual heatmaps and uncertainty maps.

This keeps the explanation style aligned with each model family instead of pretending that
all models expose the same notion of "where the model looked".

## Repository Layout

```text
jepa-dynamics/
  configs/
    analysis/
    model/
  notebooks/
  scripts/
  src/jd/
    adapters/
    data/
    hooks/
    metrics/
    runners/
    utils/
    viz/
```

The current scaffold already includes the adapter base class, a CLI entry point,
hook containers, metric stubs, dump helpers, and report placeholders.

## CLI

```bash
jd extract --model ijepa --ckpt path/to.ckpt --data imagenet_sample/
jd compare --model-a dino --model-b dino --suite repr --run-a outputs/run_a --run-b outputs/run_b
jd sweep-mask --model ijepa --ratios 0.1 0.2 0.4 0.6
jd temporal --model vjepa --video sample.mp4 --horizons 1 2 4 8
jd report --run outputs/run_001
```

Sweep commands also support:

```bash
jd sweep-mask --model ijepa --data samples/images --ratios 0.1 0.2 --benchmark-no-reuse
jd temporal --model vjepa --video samples/videos --horizons 1 2 --benchmark-no-reuse
jd temporal --model vjepa --video samples/videos --horizons 1 2 --no-reuse
```

Local regression wrapper:

```bash
python scripts/run_samples_regression.py --suite quick
python scripts/run_samples_regression.py --suite compare
```

The current implementation executes end to end for:

- DINO legacy representation extraction and attention overlays
- layer-wise DINO CLS attention and attention-rollout browsing
- per-head DINO rollout inspection, including head-by-layer rollout progression
- synthetic I-JEPA and synthetic V-JEPA predictor extraction
- cache-backed V-JEPA2 predictor extraction and temporal sweeps
- official-repo `V-JEPA 2.1` `ViT-L/16` representation extraction through `.github/vjepa2`
- first `V-JEPA 2` vs `V-JEPA 2.1` repr compare on a shared sample video
- mixed-resolution repr compare for `256 vs 384` video models through a shared resampling rule
- mixed-resolution predictor compare for image and video runs through shared resampled
  uncertainty, mask, and residual grids
- `V-JEPA 2 / 2.1` compare-specific layout, normalized metric, and shared-layer summary sections
- `V-JEPA 2 / 2.1` temporal band summaries for context deltas and shared-layer deltas
- sweep runners that reuse a loaded adapter and decoded sample across child runs
- sweep parent reports that expose adapter/sample reuse status, plus child reports with execution context
- sweep parent reports that expose wall-clock timing and reuse-benefit summaries
- optional no-reuse benchmark baselines for sweep timing, with parent reports that show
  total-vs-child timing deltas and the faster mode for each comparison scope
- sweep parent reports that show clickable child-run thumbnails
- compare runs across compatible extract outputs, including layer-wise delta overlays and HTML reports
- representation compare across image and video runs when token layouts are grid-compatible, plus
  mixed-resolution video repr compare through a shared resampled token-norm grid
- predictor compare overlays for unmatched hotspots, including unique residual heatmaps for run A/B
- predictor compare summaries for mixed-resolution or mixed-frame layouts, including shared-grid
  overlap stats and temporal band rows
- publication-style summary figures for extract and compare runs under `publication/*.png`
- image inputs from `.pt` / `.npy` / `.png` / `.jpg`
- video inputs from `.pt` tensors or decoded `.mp4` / `.mov` / `.avi` / `.webm` / `.mkv`
- directory-backed sample inputs such as `samples/images` and `samples/videos`
- extract-time config overrides through `--set key=value`
- a reusable `samples/`-based regression script that writes step logs plus
  `outputs/samples_regression_<timestamp>/summary.json`

Compare reports now write:

- `metrics.json` for shared scalar deltas
- `tables.json` for matched residual rows, unique hotspots, and resampled compare summaries
- `overlays/manifest.json` for compare delta heatmaps, unique masks, and unique residual overlays
  when runs share the same sample
- `report.html` with linked source runs, tables, and overlay cards

Persistent checkpoints and synthetic validation assets should live under
`artifacts/model_assets/`, not under `outputs/`. Treat `outputs/` as disposable run products
that can be cleared periodically.

Current extract preflight also writes an `analysis_support` map into each run manifest and blocks
unsupported combinations before sample decoding. At the moment:

- `repr` is the primary supported path across all validated adapters
- `predictor` is supported for `ijepa`, `vjepa`, `vjepa2`, and `vjepa2official` when the checkpoint
  exposes compatible target and predictor dimensions
- `vjepa21 --analysis predictor` is intentionally blocked because the official distillation
  checkpoint emits `1664`-dim predictor outputs while the available encoder targets are `1024`-dim
- `training` is intentionally out of scope for the current phase and blocks at preflight

Current `V-JEPA 2 / 2.1` note:

- `V-JEPA 2.1` official `ViT-L/16` local checkpoint validation is working
- the current `V-JEPA 2` vs `2.1` compare uses the cached Hugging Face `V-JEPA 2` baseline plus
  the official-repo `V-JEPA 2.1` path
- the direct official `artifacts/model_assets/official_vjepa2/vitl.pt` file in this workspace is currently
  corrupted or incomplete
- the official `V-JEPA 2.1` distillation checkpoint projects predictor outputs into a teacher
  space that does not match the available encoder token dimension, so real `2 vs 2.1`
  predictor compare is still pending a supported target path
- for now, using Hugging Face as the `V-JEPA 2` checkpoint source is an accepted project policy

## Research Questions

JEPA-Dynamics is designed as research infrastructure, not only a visualization project.
The README should foreground questions such as:

- How do teacher-driven invariance in DINO and predictive abstraction in I-JEPA differ in
  feature geometry?
- Does I-JEPA residual reflect semantic ambiguity, raw difficulty, or both?
- How does V-JEPA temporal consistency trade off against motion sensitivity?
- Do collapse and anisotropy metrics predict downstream robustness?
- Does dense predictive loss in V-JEPA 2.1 improve both smoothness and discrimination?

## Current Roadmap

See [NEXT_STEPS.md](/c:/Users/15ffg/Desktop/Lab/JEPA/NEXT_STEPS.md) for the execution plan.
