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

## Current Focus

The repository has moved from scaffold-only to a partial executable path for:

- DINO-style checkpoint loading
- frozen-feature extraction
- tensor and metric dumps
- minimal HTML reporting
- executable mask and temporal sweep runs
- report-driven overlay regeneration from saved artifacts
- cross-run compare reports with delta overlays and unmatched-hotspot residual views

## Source Hints

`.devmd/model_list` is the scratchpad for real model source references. The current configs mirror
the usable Hugging Face entries from that file, so `jd extract` / `jd temporal` can often run
without an explicit `--ckpt` when `hf_repo_id` is present in `configs/model/*.yaml`.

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
- `numpy==2.4.4`
- `PyYAML==6.0.3`

Avoid `torch==2.11.0` here. It installed but failed on import with a Windows DLL init error.
