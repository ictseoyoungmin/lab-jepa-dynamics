# Implementation Status

## Done

- Repo scaffold created under `src/jd/`, `configs/`, `scripts/`, `notebooks/`.
- README rewritten around the three dynamics layers:
  `representation`, `predictive`, `optimization/teacher`.
- Observation-centric adapter API defined in `src/jd/adapters/base.py`.
- CLI scaffold added in `src/jd/cli.py`.
- Core metric stubs added under `src/jd/metrics/`.
- `.devmd/` continuation notes created.
- Local DINO-style ViT backbone added in `src/jd/backbones/dino_vit.py`.
- DINO adapter now loads a checkpoint, normalizes state-dict keys, and extracts:
  `context`, `layer_tokens`, `attention`, `teacher_outputs`.
- `jd extract` now writes `manifest.json`, `metadata.json`, `metrics.json`, `tensors.pt`,
  and `report.html`.
- `jd extract` now resolves checkpoint sources from `--ckpt` or from model config
  `checkpoint` / `hf_repo_id`.
- Synthetic DINO checkpoint verification succeeded end to end.
- Official DINO backbone-only checkpoint verification succeeded end to end.
- Local I-JEPA image backbone and predictor path added.
- I-JEPA adapter now extracts:
  `context`, `layer_tokens`, `target`, `prediction`, `residual`, `uncertainty_map`, `mask_map`.
- Synthetic I-JEPA predictor extraction and report generation succeeded end to end.
- Real I-JEPA config-backed extract now fails gracefully with a blocked run and a Windows
  large-safetensors guard instead of hard-aborting the process.
- Local V-JEPA video backbone and predictor path added.
- V-JEPA adapter now extracts:
  `context`, `layer_tokens`, `target`, `prediction`, `residual`, `uncertainty_map`,
  `mask_map`, `temporal_tokens`.
- Synthetic V-JEPA predictor extraction and report generation succeeded end to end.
- `jd sweep-mask` and `jd temporal` now execute child extract runs and write aggregate reports.
- `jd report` now regenerates image/video overlay artifacts from `tensors.pt` and `sample_path`.
- Extract reports now embed preview, uncertainty, heatmap, and mask overlay images when present.
- DINO reports now also embed CLS attention, attention-rollout, and per-head attention overlays
  plus top patch and head ranking tables.
- DINO reports now also include layer-wise CLS attention and layer-wise attention-rollout contact
  sheets plus progression summary tables.
- DINO reports now also include per-head attention-rollout contact sheets plus rollout-head
  ranking tables.
- JEPA reports now include token-level residual ranking tables with spatial or temporal
  localization, cosine alignment, and norm breakdowns.
- `jd compare` now executes real compare runs for `repr` and `predictor` suites.
- Compare runs now write `metrics.json`, `tables.json`, `report.html`, and
  `overlays/manifest.json`.
- Compare reports now render shared metric deltas, matched residual deltas, unique hotspots,
  and delta overlay cards.
- Predictor compare runs now emit uncertainty-delta, residual-delta, and unique-mask overlays for
  image and video inputs when both runs share the same sample.
- Predictor compare runs now also emit unique residual hotspot heatmaps and summary tables for
  positions that appear only in run A or only in run B.
- Representation compare runs now emit patch-token, CLS-attention, and attention-rollout delta
  overlays for image inputs when both runs share the same sample.
- Sample loading now supports directory resolution for `.mp4`, `.mov`, `.avi`, `.webm`, and `.mkv`
  in addition to tensor and image files.
- `load_sample_tensor` now decodes video files through `imageio` / `imageio-ffmpeg`, uniformly
  samples to the adapter `num_frames`, and resizes frames to the configured `image_size`.
- Overlay regeneration and compare overlay generation now reuse the same `num_frames`-aware sample
  loading path for video files.
- Real sample-image validation succeeded on `.cache\samples\images\daily_013.jpg`.
- Real sample-video validation succeeded on `.cache\samples\videos\1000001212.mp4`.
- Real sample-video compare validation succeeded on the V-JEPA2 temporal sweep child runs built
  from `.cache\samples\videos\1000001212.mp4`.
- Real V-JEPA2 Hugging Face weights loaded successfully from `.cache/huggingface`.
- Real V-JEPA2 predictor extraction succeeded end to end.
- Real V-JEPA2 config-backed extract without `--ckpt` succeeded end to end from cache.
- Real V-JEPA2 temporal sweep succeeded end to end for horizons `2`, `4`, and `8`.
- Overlay regeneration succeeded on image runs, 4-frame video runs, and 16-frame temporal runs.
- DINO attention and per-head overlay regeneration succeeded on the official backbone validation run.
- I-JEPA and V-JEPA2 residual-token summaries succeeded on validated predictive runs.
- Real I-JEPA Hugging Face weights are cached in `.cache/huggingface`, but direct model
  instantiation is still blocked on this Windows host by the large single safetensors file.

## In Progress

- Full official DINO checkpoint download is incomplete; backbone-only validation is done.
- Real I-JEPA cache-backed loading is guarded and documented, but a successful end-to-end
  forward pass still needs a larger host or different storage/runtime setup.
- Real V-JEPA2 validation is done; original V-JEPA checkpoint validation is still open.
- Predictive and temporal overlays exist as static PNG contact sheets, but not yet as interactive
  scrubbers or dashboard widgets.
- DINO attention overlays now include per-head last-layer CLS inspection, layer-wise browsing, and
  per-head rollout inspection.
- Compare overlays are static PNG/contact-sheet outputs; they are not yet interactive viewers.
- Compare reports now expose unmatched hotspot intensity directly, but they still stop at static
  PNG/contact-sheet outputs instead of interactive browsing.
- Original V-JEPA checkpoint compatibility is still open.
- V-JEPA2 real sample-video temporal sweeps work, but they are slow enough on this machine that
  long commands should get generous timeouts.

## Key Constraints

- There is no vendored official DINO repository inside this workspace.
- Use the local `.venv`; the global/default Python environment should not be assumed to have the
  required dependencies.
- The near-term implementation should remain an overlay layer, not a training framework.

## Immediate Next Resume Point

If resuming later, start here:

1. Read `verification.md` and rerun the validated cache-backed `vjepa2` commands if needed.
2. Reuse the executable sweep runners instead of manual per-horizon/per-ratio extract loops.
3. Resolve real I-JEPA runtime loading on a host that can map the cached `model.safetensors`.
4. Validate against an original V-JEPA checkpoint if one is added to `.devmd/model_list`.
5. Then extend deeper DINO head/layer browsing or improve sweep/runtime efficiency on top of the
   current static PNG path.
