# Compare Runner Notes

## Goal

Turn two finished extract runs into a third compare run with:

- shared metric deltas
- matched residual/token tables
- unique hotspot tables
- compare-time overlay artifacts
- a standalone HTML report

## Current Coverage

- `suite=repr`
  shared scalar metric deltas
- `suite=predictor`
  shared scalar metric deltas plus positional residual comparison
- `suite=training`
  scalar-only placeholder with warning

## Output Contract

```text
outputs/
  <model_a>_vs_<model_b>_<suite>_YYYYMMDD_HHMMSS_microseconds/
    manifest.json
    metadata.json
    metrics.json
    tables.json
    report.html
    overlays/
      manifest.json
      ...
```

## Current Overlay Logic

Predictor image compare:

- uncertainty delta: `uncertainty_map_b - uncertainty_map_a`
- residual delta on matched masked positions
- unique mask overlays for positions only present in run A or run B
- unique residual hotspot overlays and top-hotspot summaries for positions only present in
  run A or run B
- mixed-resolution fallback that resamples uncertainty, mask, and residual maps to a shared
  grid and emits `Predictor Grid Summary` rows

Predictor video compare:

- temporal uncertainty delta contact sheet
- temporal residual delta contact sheet
- unique temporal mask contact sheets
- unique temporal residual hotspot contact sheets and top-hotspot summaries
- mixed-resolution or mixed-frame fallback that resamples predictor volumes to a shared
  `time x height x width` grid and emits temporal band summaries

Representation image compare:

- patch-token delta map from context token differences
- CLS attention delta map
- attention rollout delta map
- layer-wise patch-token delta contact sheets
- layer-wise CLS-attention delta contact sheets
- layer-wise attention-rollout delta contact sheets

Representation video compare:

- temporal patch-token delta contact sheet from context token differences
- top temporal patch-token delta summary
- frame-wise temporal context delta profile
- layer-wise temporal token delta contact sheets
- layer-wise temporal token delta progression table
- mixed-resolution fallback that resamples token-norm volumes to a shared grid when
  `image_size` or token layouts differ
- `V-JEPA 2 / 2.1` compare-specific layout summary, normalized metric delta table, and
  shared-layer delta summary table
- `V-JEPA 2 / 2.1` temporal band summary for context deltas and per-layer deltas

## Important Assumptions

- compare overlays only render when both runs share the same `sample_path`
- exact tensor-pair overlays prefer shape compatibility
- predictor positional comparison is driven by `mask_map`
- predictor compare can now also fall back to a shared resampled uncertainty/mask/residual grid
  when layout shapes differ
- video repr compare can also fall back to a shared resampled token-norm grid when token layouts
  differ across runs

## Verified Runs

- `outputs\ijepa_vs_ijepa_predictor_20260402_004014_444429`
- `outputs\vjepa2_vs_vjepa2_predictor_20260402_004014_396019`
- `outputs\ijepa_vs_ijepa_predictor_20260403_034739_499645`
- `outputs\vjepa2_vs_vjepa2_predictor_20260403_034628_454611`
- `outputs\dino_vs_dino_repr_20260402_004014_238640`
- `outputs\dino_vs_dino_repr_20260403_204434_385432`
- `outputs\dino_vs_dino_repr_20260404_003404_368604`
- `outputs\vjepa_vs_vjepa_repr_20260404_003601_926162`
- `outputs\vjepa2_vs_vjepa21_repr_20260404_050654_081041`
- `outputs\vjepa2_vs_vjepa21_repr_20260404_052108_980326`
- `outputs\vjepa2_vs_vjepa21_repr_20260404_053307_506400`
- `outputs\ijepa_vs_ijepa_predictor_20260404_055322_896271`
- `outputs\vjepa_vs_vjepa_predictor_20260404_055705_457318`

## Next Targets

- decide whether `V-JEPA 2.1` predictor compare should use a distillation-space surrogate or wait
  for a checkpoint path with compatible prediction targets
- interactive compare dashboard after the static report path is stable
- richer video-side repr summaries beyond temporal norm maps
