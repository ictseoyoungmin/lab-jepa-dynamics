# V-JEPA Adapter Notes

## Goal

Provide a frozen-checkpoint video JEPA path that exposes:

- flattened temporal context tokens
- target tokens from masked future frames
- predictor output
- residual tokens
- spatio-temporal uncertainty volume

## Current Synthetic Design

The current local path uses:

- frame-wise ViT encoder
- frame-wise target encoder
- predictor conditioned on context summary plus flattened spatio-temporal position

The masked region is currently the last `temporal_mask_frames` frames.
That is enough to validate tensor contracts for temporal prediction analysis.

## Observation Units

- `context`
  flattened visible frame-patch tokens
- `layer_tokens`
  flattened layer-wise temporal tokens
- `target`
  target tokens from masked future frames
- `prediction`
  predictor output for masked future frames
- `residual`
  prediction minus target
- `uncertainty_map`
  residual norm scattered back into a `[frame, patch_row, patch_col]` volume
- `mask_map`
  boolean spatio-temporal mask
- `temporal_tokens`
  alias for temporal context tokens

## Resume Recommendation

The Hugging Face `facebook/vjepa2-vitl-fpc64-256` real checkpoint path is now validated, and
`jd temporal` now executes actual multi-horizon child runs from cache.

Next steps:

- validate against an original V-JEPA checkpoint if one is added to `.devmd/model_list`
- optimize repeated sweep execution so V-JEPA2 weights are not reloaded for every horizon
- render temporal overlays directly from the stored `uncertainty_map` volumes
