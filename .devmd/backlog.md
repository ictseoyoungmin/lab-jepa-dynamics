# Backlog

## Priority After Current Pass

Training-time instrumentation is intentionally excluded from this backlog for now.

1. Decide whether `V-JEPA 2.1` predictor comparison should use a distillation-space surrogate or
   wait for a checkpoint / teacher path that exposes compatible prediction targets.
2. Resolve real I-JEPA runtime loading under current memory limits.
3. Add multi-sample iteration plus aggregate ranking so reports can surface top unstable / uncertain
   cases instead of only one resolved sample.
4. Add child-preview selection controls so parent reports can switch between preview / uncertainty / mask.
5. Add step filtering, cached rerun behavior, or profile presets on top of the existing
   `samples/` regression script.
6. Consider a benchmark summary plot or badge so `total` vs `child-only` timing differences are
   visually obvious in the HTML report.

## Medium-Term

- Add report templates for predictive and temporal suites.
- Extend compare-time representation summaries beyond temporal norm maps and add trajectory views.
- Add parquet export when `pandas` and `pyarrow` are available.
- Add official full-checkpoint download retry or resume support.
- Add official `V-JEPA 2.1` predictor-path support only if a compatible teacher/target path or
  an explicit distillation-space surrogate is accepted.
- Add lightweight GIF or scrubber output for video overlays.
- Keep original `V-JEPA` checkpoint compatibility as a lower-priority track behind `V-JEPA 2 / 2.1`.
- Keep `vjepa2official` and GitHub `vitl.pt` recovery as optional compatibility work, not as the
  primary `V-JEPA 2` path.

## Known Risks

- Exact compatibility with official DINO checkpoints may need key remapping tweaks.
- Exact compatibility with official I-JEPA checkpoints will likely need key remapping tweaks.
- Exact compatibility with official V-JEPA-family checkpoints will likely need key remapping tweaks.
- Large Hugging Face checkpoints can download successfully but still fail to instantiate on CPU.
- Official direct-download checkpoints can also land in a truncated state and should be validated
  before spending time on adapter debugging.
- Windows may hard-abort on single safetensors files larger than 2 GB before Python can catch
  the failure unless preflight guards are in place.
- Attention tensors can become large quickly; dump policy may need downsampling.
- HTML report should stay lightweight and not depend on notebook tooling.
- Windows `torch` wheel compatibility can regress by version; keep the known-good version noted.
