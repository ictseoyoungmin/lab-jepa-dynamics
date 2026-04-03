# Next Steps

## Immediate Build Plan

1. Adapter integration
   Implement checkpoint loading for `DINO`, `I-JEPA`, and `V-JEPA`.
   Map each official model to the observation-unit API in `src/jd/adapters/`.

2. Frozen checkpoint extraction
   Wire forward hooks for layer tokens, attention, residuals, and teacher outputs.
   Save tensor dumps plus JSON metadata for single-image and single-video samples.

3. Core metrics
   Finish the first common metric set:
   `norm drift`, `effective rank`, `anisotropy`, `cosine trajectory`, `linear CKA`.

4. Model-specific metrics
   Add two targeted analyzers per family:
   `DINO`: teacher agreement and attention specialization.
   `I-JEPA`: mask residual and context sufficiency.
   `V-JEPA`: temporal horizon fidelity and motion-conditioned residual.

5. Reports
   Convert runner outputs into HTML summaries with:
   unstable samples, uncertain masks, temporal failure cases, and overlay previews.

## MVP Sequence

### MVP-1

- Frozen checkpoint only
- Feature dump
- PCA or UMAP prep
- Norm, spectrum, cosine drift
- Attention visualization

### MVP-2

- Random mask sweep
- Block size sweep
- Frame stride sweep
- Temporal horizon sweep
- Residual and uncertainty maps

### MVP-3

- Training log integration
- Step-wise geometry
- EMA drift
- Collapse early warning
- Run comparison

### MVP-4

- Streamlit or Gradio dashboard
- Layer trajectory browser
- Interactive mask perturbation
- Temporal scrubber for video overlays

## Suggested Implementation Order For The Next Coding Pass

1. Plug one real image backbone into `DINOAdapter`.
2. Make `jd extract` produce a valid run directory on one sample.
3. Make the first report from dumped tensors only.
4. Add `I-JEPA` mask sweeps.
5. Add `V-JEPA` temporal sweeps.

