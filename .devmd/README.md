# Development Notes

This folder is the continuation log for JEPA-Dynamics.

Read these files first before resuming implementation:

1. `implementation-status.md`
2. `dino-adapter.md`
3. `ijepa-adapter.md`
4. `vjepa-adapter.md`
5. `extraction-reporting.md`
6. `verification.md`
7. `backlog.md`
8. `model_list`
9. `overlay-rendering.md`
10. `compare-runner.md`
11. `sample-media.md`
12. `sweep-optimization.md`
13. `no-reuse-benchmark.md`
14. `vjepa2-official.md`
15. `analysis-support.md`
16. `regression-script.md`

## Current Focus

The repository has moved from scaffold-only to a partial executable path for:

- DINO-style checkpoint loading
- frozen-feature extraction
- tensor and metric dumps
- minimal HTML reporting
- executable mask and temporal sweep runs
- report-driven overlay regeneration from saved artifacts
- cross-run compare reports with delta overlays and unmatched-hotspot residual views
- sweep runners that reuse loaded adapters and decoded samples across child runs
- report rendering that now exposes sweep reuse state and child execution context
- DINO browsing that now includes head-by-layer rollout progression matrices
- representation compare that now includes layer-wise token and attention delta summaries for
  image and video token layouts
- predictor compare that now falls back to shared resampled uncertainty, mask, and residual grids
  when image/video layouts differ
- sweep reporting that now includes timing and reuse-benefit summaries
- sweep runners that now support `--no-reuse` and `--benchmark-no-reuse`
- sweep parent reports that now include child preview thumbnails
- local untracked sample mirrors under `samples/images` and `samples/videos`
- official-repo `V-JEPA 2.1` ViT-L repr extraction through `.github/vjepa2`
- first `V-JEPA 2` vs `V-JEPA 2.1` repr compare on the same real sample video

Current execution scope is frozen-checkpoint analysis only. Training-time dynamics, EMA/log
integration, and live training dashboards are deferred.

## Source Hints

`.devmd/model_list` is the scratchpad for real model source references. The current configs mirror
the usable Hugging Face entries from that file, so `jd extract` / `jd temporal` can often run
without an explicit `--ckpt` when `hf_repo_id` is present in `configs/model/*.yaml`.

For repeatable local validation, the workspace also mirrors media from `.cache/samples` into
ignored `samples/images` and `samples/videos` directories.

For `V-JEPA 2 / 2.1`, use `.github/vjepa2` as the code reference. Current local checkpoint status:

- `artifacts/model_assets/official_vjepa2/vjepa2_1_vitl_dist_vitG_384.pt`: validated with the official-repo adapter
- `artifacts/model_assets/official_vjepa2/vitl.pt`: currently corrupted or incomplete on disk
- `.cache/huggingface/models--facebook--vjepa2-vitl-fpc64-256/.../model.safetensors`: usable as the
  accepted `V-JEPA 2` baseline path for now

Synthetic checkpoints and large local checkpoint files should also live under
`artifacts/model_assets/`. Keep `outputs/` disposable so run directories can be deleted freely.

## Environment Notes

At the time these notes were first written, the default Python environment did not include:

- `torch`
- `numpy`
- `PyYAML`
- `Pillow`

That meant code could be authored, but not executed.

Current verified environment:

- local venv: `.venv`
- cache dir: `.uv-cache`
- `torch==2.5.1+cpu`
- `torchvision==0.20.1+cpu`
- `numpy==2.4.4`
- `PyYAML==6.0.3`
- `timm==1.0.26`
- `einops==0.8.2`

Avoid `torch==2.11.0` here. It installed but failed on import with a Windows DLL init error.
