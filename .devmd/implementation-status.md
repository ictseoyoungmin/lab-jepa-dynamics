# Implementation Status

## Done

- Repo scaffold created under `src/jd/`, `configs/`, `scripts/`, `notebooks/`.
- README and planning docs now treat `representation` and `predictive` analysis as the active
  implementation scope, with training-time dynamics deferred.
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
- `jd extract` now accepts config overrides through `--set key=value`.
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
- `jd sweep-mask` and `jd temporal` now preload and reuse a single adapter plus decoded sample
  tensor across child runs when checkpoint and sample are fixed.
- `jd sweep-mask` and `jd temporal` now also support `--no-reuse` plus
  `--benchmark-no-reuse` for direct timing baselines.
- Sweep parent reports now show `reuse_status`, and child extract reports now show
  `execution_context` when present.
- Sweep parent reports now also show wall-clock timing, child run durations, and reuse-benefit
  summaries.
- Sweep parent reports now also show no-reuse benchmark summaries and benchmark child-run tables
  when requested.
- Sweep parent reports now also show clickable child-run preview thumbnails sourced from each
  child overlay manifest.
- `jd report` now regenerates image/video overlay artifacts from `tensors.pt` and `sample_path`.
- Extract reports now embed preview, uncertainty, heatmap, and mask overlay images when present.
- DINO reports now also embed CLS attention, attention-rollout, and per-head attention overlays
  plus top patch and head ranking tables.
- DINO reports now also include layer-wise CLS attention and layer-wise attention-rollout contact
  sheets plus progression summary tables.
- DINO reports now also include per-head attention-rollout contact sheets plus rollout-head
  ranking tables.
- DINO reports now also include head-by-layer rollout progression matrices plus a
  per-head-per-layer rollout progression table.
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
- Predictor compare now also falls back to shared resampled uncertainty, mask, and residual grids
  when image or video layouts differ across runs.
- Mixed-resolution predictor compare now writes `Predictor Grid Summary` rows and, for video,
  `Predictor Temporal Band Summary` rows.
- Representation compare runs now emit patch-token, CLS-attention, and attention-rollout delta
  overlays for image inputs when both runs share the same sample.
- Representation compare runs now also emit layer-wise patch-token delta, layer-wise CLS-attention
  delta, and layer-wise rollout-delta contact sheets plus progression tables.
- Representation compare runs now also emit temporal patch-token delta overlays and layer-wise
  temporal token progression summaries for video inputs when token layouts are grid-compatible.
- Sample loading now supports directory resolution for `.mp4`, `.mov`, `.avi`, `.webm`, and `.mkv`
  in addition to tensor and image files.
- `load_sample_tensor` now decodes video files through `imageio` / `imageio-ffmpeg`, uniformly
  samples to the adapter `num_frames`, and resizes frames to the configured `image_size`.
- Overlay regeneration and compare overlay generation now reuse the same `num_frames`-aware sample
  loading path for video files.
- Local sample mirrors now exist under ignored `samples\images` and `samples\videos`.
- `make_run_dir` now retries on collision so parallel extracts with the same stem get distinct
  output directories.
- Real sample-image validation succeeded on `samples\images\daily_013.jpg`.
- Real sample-video validation succeeded on `samples\videos\1000001212.mp4`.
- Real sample-video compare validation succeeded on the V-JEPA2 temporal sweep child runs built
  from `samples\videos\1000001212.mp4`.
- Directory-based `samples\images` DINO extract and repr compare validation succeeded.
- Directory-based `samples\videos` V-JEPA repr extract and repr compare validation succeeded.
- Directory-based `samples\images` I-JEPA mask sweep benchmark validation succeeded.
- Directory-based `samples\videos` V-JEPA temporal sweep benchmark validation succeeded.
- Direct `--no-reuse` image sweep validation succeeded and correctly skips redundant benchmarks.
- Real V-JEPA2 Hugging Face weights loaded successfully from `.cache/huggingface`.
- Real V-JEPA2 predictor extraction succeeded end to end.
- Real V-JEPA2 config-backed extract without `--ckpt` succeeded end to end from cache.
- Real V-JEPA2 temporal sweep succeeded end to end for horizons `2`, `4`, and `8`.
- Official-repo `V-JEPA 2.1` ViT-L checkpoint loading now works through `.github/vjepa2`.
- Official-repo `V-JEPA 2.1` ViT-L repr extraction succeeded end to end on `samples\videos`.
- Official-repo `V-JEPA 2` now supports predictor extraction through `vjepa2official`.
- First `V-JEPA 2` vs `V-JEPA 2.1` repr compare succeeded on the same real sample video by
  pairing the Hugging Face `V-JEPA 2` path with the official-repo `V-JEPA 2.1` path.
- `V-JEPA 2` Hugging Face weights are now accepted as the primary baseline path because the
  GitHub-hosted `vitl.pt` checkpoint path is currently unreliable.
- Synthetic `256px` I-JEPA and synthetic `256px / 8f` V-JEPA checkpoints were generated for
  mixed-layout compare validation.
- Mixed-resolution `256 vs 384` video repr compare now uses a shared render config plus
  resampled token-norm grids, and emits overlay artifacts instead of scalar-only output.
- Mixed-resolution video repr compare now also emits frame-wise temporal delta profiles and
  richer layer-wise mean/peak delta summaries.
- `V-JEPA 2 / 2.1` compare reports now also include layout summary, normalized metric deltas,
  and shared-layer delta tables.
- `V-JEPA 2 / 2.1` compare reports now also include early/mid/late temporal band summaries for
  context deltas and shared-layer deltas.
- Mixed-resolution image predictor compare validation succeeded on
  `outputs\ijepa_vs_ijepa_predictor_20260404_055322_896271`.
- Mixed-resolution video predictor compare validation succeeded on
  `outputs\vjepa_vs_vjepa_predictor_20260404_055705_457318`.
- Persistent synthetic and official checkpoints are now intended to live under
  `artifacts\model_assets\`, not under `outputs\`.
- Extract runs now write adapter-level `analysis_support` into `manifest.json` and block
  unsupported analysis modes before sample decoding.
- `scripts\run_samples_regression.py` now provides reusable `quick`, `compare`, and `full`
  sample-based regression suites that shell through `jd.cli` and write per-step logs plus
  aggregate summaries.
- Extract and compare reports now also write publication-style summary figures under each run's
  `publication\` directory and embed them into HTML reports.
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
  per-head rollout inspection plus head-by-layer rollout progression.
- Compare overlays are static PNG/contact-sheet outputs; they are not yet interactive viewers.
- Compare reports now expose unmatched hotspot intensity directly, but they still stop at static
  PNG/contact-sheet outputs instead of interactive browsing.
- Sweep reports surface reuse state, timing, and visual child previews, but they still do not
  compare against a true no-reuse timing baseline.
- Original V-JEPA checkpoint compatibility is intentionally deprioritized behind `V-JEPA 2 / 2.1`.
- `vjepa2official` remains available for compatibility work, but it is no longer the default
  validation target for `V-JEPA 2`.
- `V-JEPA 2.1` predictor work is blocked by a real output-dimension mismatch:
  predictor outputs are `1664`-dimensional while available encoder target tokens are `1024`-dimensional.
- V-JEPA2 real sample-video temporal sweeps work, but they are slow enough on this machine that
  long commands should get generous timeouts.
- The regression wrapper validates current sample-based paths, but it still runs sequentially and
  does not yet support step filtering or cached reuse across invocations.
- Training-time dynamics are intentionally excluded from the current execution plan.

## Key Constraints

- There is no vendored official DINO repository inside this workspace.
- Use the local `.venv`; the global/default Python environment should not be assumed to have the
  required dependencies.
- The near-term implementation should remain an overlay layer, not a training framework.

## Immediate Next Resume Point

If resuming later, start here:

1. Read `vjepa2-official.md` and `verification.md`.
2. Reuse the validated `vjepa2` Hugging Face baseline plus `vjepa21` official-repo path.
3. Decide whether `V-JEPA 2.1` predictor comparison should use a distillation-space surrogate or
   wait for a checkpoint/teacher path that exposes compatible prediction targets.
4. Resolve real I-JEPA runtime loading on a host that can map the cached `model.safetensors`.
5. Then add preview-selection controls or step filtering / reuse improvements on top of the current
   `samples/`-based regression path.
