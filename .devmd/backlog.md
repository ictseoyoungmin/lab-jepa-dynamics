# Backlog

## Priority After Current Pass

1. Resolve real I-JEPA runtime loading under current memory limits.
2. Validate against an original V-JEPA checkpoint or add one to `.devmd/model_list`.
3. Optimize sweeps so repeated child runs can reuse a loaded model when possible.
4. Add deeper DINO browsing such as per-head rollout progression across layers, not only final maps.
5. Add compare-time layer-wise representation summaries beyond the current last-state delta views.

## Medium-Term

- Add dataset iteration instead of single-sample extraction only.
- Add report templates for predictive and temporal suites.
- Add compare-time layer-wise representation summaries beyond the current patch/attention deltas.
- Add parquet export when `pandas` and `pyarrow` are available.
- Add official full-checkpoint download retry or resume support.
- Add lightweight GIF or scrubber output for video overlays.

## Known Risks

- Exact compatibility with official DINO checkpoints may need key remapping tweaks.
- Exact compatibility with official I-JEPA checkpoints will likely need key remapping tweaks.
- Exact compatibility with official V-JEPA checkpoints will likely need key remapping tweaks.
- Large Hugging Face checkpoints can download successfully but still fail to instantiate on CPU.
- Windows may hard-abort on single safetensors files larger than 2 GB before Python can catch
  the failure unless preflight guards are in place.
- Attention tensors can become large quickly; dump policy may need downsampling.
- HTML report should stay lightweight and not depend on notebook tooling.
- Windows `torch` wheel compatibility can regress by version; keep the known-good version noted.
