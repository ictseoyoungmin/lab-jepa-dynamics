# Overlay Rendering Notes

## Goal

Turn saved run artifacts into human-readable attention / attribution style overlays without
requiring the model to run again.

## Current Path

The renderer now rebuilds overlays from:

- `metadata.json`
- `tensors.pt`
- `sample_path`

That means `jd report --run ...` is enough to regenerate overlays for an existing extract run.

`jd compare` now also writes its own overlay manifest under the compare run directory when both
source runs share the same sample path.

The renderer path now also emits a publication-style summary figure under `publication/` for both
extract and compare runs. These figures are intended as the first paper-ready export layer on top
of the debugging-oriented overlays.

## Generated Artifacts

Per extract run, overlays are written under:

```text
<run_dir>/
  overlays/
    manifest.json
    input_preview.png
    uncertainty_overlay.png
    uncertainty_heatmap.png
    mask_overlay.png
```

When attention tensors are available, image runs can also emit:

- `attention_overlay.png`
- `attention_heatmap.png`
- `attention_layers_heatmap.png`
- `attention_layers_overlay.png`
- `attention_rollout_overlay.png`
- `attention_rollout_heatmap.png`
- `attention_rollout_layers_heatmap.png`
- `attention_rollout_layers_overlay.png`
- `attention_rollout_heads_heatmap.png`
- `attention_rollout_heads_overlay.png`
- `attention_rollout_head_layers_heatmap.png`
- `attention_rollout_head_layers_overlay.png`
- `attention_heads_heatmap.png`
- `attention_heads_overlay.png`

For image runs:

- `input_preview.png`
  original sample
- `uncertainty_overlay.png`
  original image with uncertainty heatmap blended on top
- `uncertainty_heatmap.png`
  heatmap only
- `mask_overlay.png`
  target mask blended on top
- `attention_overlay.png`
  last-layer mean CLS to patch attention
- `attention_layers_overlay.png`
  labeled layer-by-layer CLS attention progression
- `attention_rollout_overlay.png`
  attention rollout from early to late layers
- `attention_rollout_layers_overlay.png`
  cumulative rollout after each successive layer
- `attention_rollout_heads_overlay.png`
  final rollout map for each head after accumulating attention across layers
- `attention_rollout_head_layers_overlay.png`
  head-by-layer rollout progression laid out as a matrix with heads on rows and layers on columns
- `attention_heads_overlay.png`
  labeled per-head CLS attention overlays for last-layer inspection

Summary tables can also be generated without extra image files:

- top uncertainty patches
- top residual target tokens
- top temporal uncertainty hotspots
- top temporal residual tokens
- compare-time unique residual hotspots for run A or run B
- DINO attention head ranking
- DINO attention layer progression
- DINO attention rollout progression
- DINO attention rollout head ranking
- DINO attention rollout head progression

For video runs:

- all four artifacts are contact sheets over time
- V-JEPA2 tubelet-time maps are repeated onto video frames before rendering

For compare runs:

- predictor image compares can emit uncertainty-delta, residual-delta, unique-mask, and unique
  residual hotspot overlays
- predictor video compares can emit temporal uncertainty-delta, temporal residual-delta,
  unique-mask, and unique temporal residual hotspot contact sheets
- representation compares can emit patch-token, layer-token, CLS-attention, and attention-rollout
  delta overlays, including layer-wise contact sheets
- compare reports render both the overlay cards and summary tables directly
- compare and extract reports now also embed `publication/*.png` summary figures

## Verified Runs

- `outputs\dino_repr_20260330_022223`
  DINO attention, attention-rollout, per-head overlays, and head ranking summaries
- `outputs\dino_repr_20260402_043836_173626`
  real-sample DINO attention, per-layer attention, rollout progression, per-head rollout overlays,
  and head-by-layer rollout progression
- `outputs\ijepa_predictor_20260330_043626_451244`
  extract-generated image overlays plus residual target-token summary
- `outputs\ijepa_mask_sweep_20260330_040723_878638\runs\ijepa_predictor_mask_0p4_20260330_040747_621144`
  report-regenerated image overlays
- `outputs\vjepa2_predictor_20260330_040723_872192`
  report-regenerated 4-frame video overlays
- `outputs\vjepa2_temporal_sweep_20260330_040933_980746\runs\vjepa2_predictor_horizon_8_20260330_041251_640474`
  report-regenerated 16-frame video overlays plus temporal residual-token summary
- `outputs\ijepa_vs_ijepa_predictor_20260402_004014_444429`
  compare-generated image delta overlays and compare summaries
- `outputs\vjepa2_vs_vjepa2_predictor_20260402_004014_396019`
  compare-generated temporal delta overlays and compare summaries
- `outputs\ijepa_vs_ijepa_predictor_20260403_034739_499645`
  compare-generated image unique residual overlays and unmatched hotspot summaries
- `outputs\vjepa2_vs_vjepa2_predictor_20260403_034628_454611`
  compare-generated temporal unique residual overlays and unmatched hotspot summaries
- `outputs\dino_vs_dino_repr_20260402_004014_238640`
  compare-generated representation delta overlays and compare summaries
- `outputs\dino_vs_dino_repr_20260403_204434_385432`
  compare-generated layer-wise representation delta overlays and progression summaries
- `outputs\samples_regression_20260404_202932_120911\runs\dino_repr_20260404_202940_388511`
  extract-generated publication summary figure
- `outputs\vjepa2_vs_vjepa21_repr_20260404_220648_210520`
  compare-generated publication summary figure

## Next Improvement Targets

- render child-run thumbnail previews directly into sweep parent reports
- move from static contact sheets to lightweight GIF or scrubber output for video
