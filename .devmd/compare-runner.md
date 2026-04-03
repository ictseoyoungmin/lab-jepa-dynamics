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

Predictor video compare:

- temporal uncertainty delta contact sheet
- temporal residual delta contact sheet
- unique temporal mask contact sheets
- unique temporal residual hotspot contact sheets and top-hotspot summaries

Representation image compare:

- patch-token delta map from context token differences
- CLS attention delta map
- attention rollout delta map

## Important Assumptions

- compare overlays only render when both runs share the same `sample_path`
- tensor-pair overlays require shape compatibility
- predictor positional comparison is driven by `mask_map`
- representation compare is currently image-only

## Verified Runs

- `outputs\ijepa_vs_ijepa_predictor_20260402_004014_444429`
- `outputs\vjepa2_vs_vjepa2_predictor_20260402_004014_396019`
- `outputs\ijepa_vs_ijepa_predictor_20260403_034739_499645`
- `outputs\vjepa2_vs_vjepa2_predictor_20260403_034628_454611`
- `outputs\dino_vs_dino_repr_20260402_004014_238640`

## Next Targets

- representation compare for video-style token layouts
- optional layer-wise compare views instead of last-state deltas only
- interactive compare dashboard after the static report path is stable
