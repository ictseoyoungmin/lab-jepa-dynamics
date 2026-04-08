# Verification Log

## Verified On

- Date: `2026-03-30`
- OS: Windows
- Python: local `.venv`
- Working `torch` version: `2.5.1+cpu`

## Important Environment Detail

`torch==2.11.0` installed successfully but failed at import time with a Windows DLL init error.
The environment was re-pinned to `torch==2.5.1`, which imported correctly.

## Commands That Worked

Create venv:

```powershell
$env:UV_CACHE_DIR='c:\Users\15ffg\Desktop\Lab\JEPA\.uv-cache'
uv venv .venv
```

Install working dependencies:

```powershell
$env:UV_CACHE_DIR='c:\Users\15ffg\Desktop\Lab\JEPA\.uv-cache'
uv pip install --python .venv numpy pyyaml
uv pip install --python .venv --force-reinstall torch==2.5.1
```

Create synthetic checkpoint and input:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' scripts\make_synthetic_dino_ckpt.py
```

Run extract:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model dino `
  --ckpt artifacts\model_assets\synthetic_dino\synthetic_dino_teacher.ckpt `
  --data artifacts\model_assets\synthetic_dino\sample_input.pt `
  --analysis repr
```

Render report:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli report --run outputs\dino_repr_20260330_020012
```

Validate against the official DINO backbone checkpoint:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model dino `
  --ckpt outputs\official_dino\dino_deitsmall16_pretrain_backbone.pth `
  --data artifacts\model_assets\synthetic_dino\sample_input.pt `
  --analysis repr
```

Create synthetic I-JEPA checkpoint and input:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' scripts\make_synthetic_ijepa_ckpt.py
```

Run I-JEPA predictor extract:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model ijepa `
  --ckpt artifacts\model_assets\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data artifacts\model_assets\synthetic_ijepa\sample_input.pt `
  --analysis predictor
```

Create synthetic V-JEPA checkpoint and input:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' scripts\make_synthetic_vjepa_ckpt.py
```

Run V-JEPA predictor extract:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa `
  --ckpt artifacts\model_assets\synthetic_vjepa\synthetic_vjepa.ckpt `
  --data artifacts\model_assets\synthetic_vjepa\sample_video.pt `
  --analysis predictor
```

Run real V-JEPA2 extract from Hugging Face cache:

```powershell
$env:PYTHONPATH='src'
$env:HF_HOME='c:\Users\15ffg\Desktop\Lab\JEPA\.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa2 `
  --data artifacts\model_assets\synthetic_vjepa\sample_video.pt `
  --analysis predictor
```

Run executable I-JEPA mask sweep:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli sweep-mask `
  --model ijepa `
  --ckpt artifacts\model_assets\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data artifacts\model_assets\synthetic_ijepa\sample_input.pt `
  --ratios 0.1 0.4
```

Run optimized I-JEPA mask sweep with adapter/sample reuse metadata:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli sweep-mask `
  --model ijepa `
  --ckpt artifacts\model_assets\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data artifacts\model_assets\synthetic_ijepa\sample_input.pt `
  --ratios 0.1 0.4
```

Create a 16-frame validation clip and run executable V-JEPA2 temporal sweep from cache:

```powershell
& '.\.venv\Scripts\python.exe' -c "import torch; from pathlib import Path; Path('outputs/validation').mkdir(parents=True, exist_ok=True); torch.save(torch.rand(1, 16, 3, 224, 224), 'outputs/validation/sample_video_16.pt')"

$env:PYTHONPATH='src'
$env:HF_HOME='c:\Users\15ffg\Desktop\Lab\JEPA\.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
& '.\.venv\Scripts\python.exe' -m jd.cli temporal `
  --model vjepa2 `
  --video outputs\validation\sample_video_16.pt `
  --horizons 2 4 8
```

Run optimized synthetic V-JEPA temporal sweep with adapter/sample reuse metadata:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli temporal `
  --model vjepa `
  --ckpt artifacts\model_assets\synthetic_vjepa\synthetic_vjepa.ckpt `
  --video artifacts\model_assets\synthetic_vjepa\sample_video.pt `
  --horizons 1 2
```

Run real I-JEPA cache-backed extract and confirm graceful blocked metadata:

```powershell
$env:PYTHONPATH='src'
$env:HF_HOME='c:\Users\15ffg\Desktop\Lab\JEPA\.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model ijepa `
  --data artifacts\model_assets\synthetic_ijepa\sample_input.pt `
  --analysis predictor
```

Regenerate overlays for an existing image run:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli report `
  --run outputs\ijepa_mask_sweep_20260330_040723_878638\runs\ijepa_predictor_mask_0p4_20260330_040747_621144
```

Regenerate DINO attention overlays for an existing representation run:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli report `
  --run outputs\dino_repr_20260330_022223
```

Regenerate overlays for an existing video run:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli report `
  --run outputs\vjepa2_temporal_sweep_20260330_040933_980746\runs\vjepa2_predictor_horizon_8_20260330_041251_640474
```

Run image predictor compare with delta overlays:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a ijepa `
  --model-b ijepa `
  --suite predictor `
  --run-a outputs\ijepa_predictor_20260330_043626_451244 `
  --run-b outputs\ijepa_mask_sweep_20260330_040723_878638\runs\ijepa_predictor_mask_0p4_20260330_040747_621144
```

Run video predictor compare with delta overlays:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa2 `
  --suite predictor `
  --run-a outputs\vjepa2_temporal_sweep_20260330_040933_980746\runs\vjepa2_predictor_horizon_4_20260330_041141_311104 `
  --run-b outputs\vjepa2_temporal_sweep_20260330_040933_980746\runs\vjepa2_predictor_horizon_8_20260330_041251_640474
```

Run representation compare with delta overlays:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a dino `
  --model-b dino `
  --suite repr `
  --run-a outputs\dino_repr_20260402_002141_648251 `
  --run-b outputs\dino_repr_20260330_022223
```

Run DINO extract on the real sample image:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model dino `
  --ckpt outputs\official_dino\dino_deitsmall16_pretrain_backbone.pth `
  --data .cache\samples\images\daily_013.jpg `
  --analysis repr
```

Run V-JEPA2 temporal sweep on the real sample MP4:

```powershell
$env:PYTHONPATH='src'
$env:HF_HOME='c:\Users\15ffg\Desktop\Lab\JEPA\.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
& '.\.venv\Scripts\python.exe' -m jd.cli temporal `
  --model vjepa2 `
  --video .cache\samples\videos\1000001212.mp4 `
  --horizons 2 4 8
```

Run compare on the real sample MP4 temporal sweep:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa2 `
  --suite predictor `
  --run-a outputs\vjepa2_temporal_sweep_20260402_043836_173626\runs\vjepa2_predictor_horizon_4_20260402_044135_044813 `
  --run-b outputs\vjepa2_temporal_sweep_20260402_043836_173626\runs\vjepa2_predictor_horizon_8_20260402_044401_184104
```

Run image compare with unique residual hotspot overlays:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a ijepa `
  --model-b ijepa `
  --suite predictor `
  --run-a outputs\ijepa_predictor_20260330_022647 `
  --run-b outputs\ijepa_mask_sweep_20260330_042152_811546\runs\ijepa_predictor_mask_0p2_20260330_042152_862408
```

Run video compare with unique residual hotspot overlays:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa2 `
  --suite predictor `
  --run-a outputs\vjepa2_temporal_sweep_20260402_043836_173626\runs\vjepa2_predictor_horizon_4_20260402_044135_044813 `
  --run-b outputs\vjepa2_temporal_sweep_20260402_043836_173626\runs\vjepa2_predictor_horizon_8_20260402_044401_184104
```

Regenerate the real-sample DINO report after layer-wise attention browse updates:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli report `
  --run outputs\dino_repr_20260402_043836_173626
```

## Verified Output Directory

`outputs\dino_repr_20260330_020012`

Contents:

- `manifest.json`
- `metadata.json`
- `metrics.json`
- `tensors.pt`
- `report.html`

## Verified Tensor Shapes

- `context`: `[1, 197, 384]`
- `layer_tokens`: `[12, 1, 197, 384]`
- `attention`: `[12, 1, 6, 197, 197]`
- `teacher_outputs`: `[1, 384]`

Additional verified outputs:

- `outputs\dino_repr_20260330_022223`
  official DINO backbone checkpoint load succeeded
- `outputs\ijepa_predictor_20260330_022647`
  synthetic I-JEPA predictor extraction succeeded
- `outputs\vjepa_predictor_20260330_023038`
  synthetic V-JEPA predictor extraction succeeded
- `outputs\vjepa2_predictor_20260330_035308`
  real V-JEPA2 Hugging Face extraction succeeded
- `outputs\vjepa2_predictor_20260330_040723_872192`
  real V-JEPA2 config-backed extract without `--ckpt` succeeded
- `outputs\ijepa_mask_sweep_20260330_040723_878638`
  executable I-JEPA mask sweep succeeded
- `outputs\ijepa_mask_sweep_20260403_162324_070933`
  optimized I-JEPA mask sweep reused a preloaded adapter and sample tensor
- `outputs\ijepa_mask_sweep_20260403_162324_070933\report.html`
  parent report now shows `Sweep Reuse`
- `outputs\ijepa_mask_sweep_20260404_000118_860452`
  optimized I-JEPA mask sweep records wall-clock timing and reuse-benefit summaries
- `outputs\ijepa_mask_sweep_20260404_000118_860452\report.html`
  parent report now shows `Sweep Timing`, `Reuse Benefit`, and `Wall Time (s)`
- `outputs\ijepa_mask_sweep_20260404_000118_860452\report.html`
  parent report now shows clickable `Sweep Previews`
- `outputs\vjepa2_temporal_sweep_20260330_040933_980746`
  executable V-JEPA2 temporal sweep succeeded
- `outputs\vjepa_temporal_sweep_20260403_162324_042838`
  optimized synthetic V-JEPA temporal sweep reused a preloaded adapter and sample tensor
- `outputs\vjepa_temporal_sweep_20260403_162324_042838\report.html`
  parent report now shows `Sweep Reuse`
- `outputs\vjepa_temporal_sweep_20260404_000118_860452`
  optimized synthetic V-JEPA temporal sweep records wall-clock timing and reuse-benefit summaries
- `outputs\vjepa_temporal_sweep_20260404_000118_860452\report.html`
  parent report now shows `Sweep Timing`, `Reuse Benefit`, and `Wall Time (s)`
- `outputs\vjepa_temporal_sweep_20260404_000118_860452\report.html`
  parent report now shows clickable `Sweep Previews`
- `outputs\ijepa_predictor_20260330_041746_400298`
  real I-JEPA cache-backed extract produced a graceful blocked run
- `outputs\ijepa_predictor_20260330_043626_451244`
  extract-generated image overlays and residual-token summary succeeded
- `outputs\dino_repr_20260330_022223\overlays`
  DINO attention, attention-rollout, and per-head overlays succeeded
- `outputs\vjepa2_temporal_sweep_20260330_040933_980746\runs\vjepa2_predictor_horizon_8_20260330_041251_640474\overlays`
  report-generated 16-frame video overlays and residual-token summary succeeded
- `outputs\ijepa_vs_ijepa_predictor_20260402_004014_444429`
  compare-generated image delta overlays and matched/unique predictor tables succeeded
- `outputs\vjepa2_vs_vjepa2_predictor_20260402_004014_396019`
  compare-generated temporal delta overlays and matched/unique predictor tables succeeded
- `outputs\dino_vs_dino_repr_20260402_004014_238640`
  compare-generated patch-token and attention delta overlays succeeded
- `outputs\dino_vs_dino_repr_20260403_204434_385432`
  compare-generated layer-wise token/attention delta overlays and progression summaries succeeded
- `outputs\dino_repr_20260402_043836_173626`
  official DINO extract on the real sample image succeeded
- `outputs\vjepa2_temporal_sweep_20260402_043836_173626`
  cache-backed V-JEPA2 temporal sweep on the real sample MP4 succeeded
- `outputs\vjepa2_vs_vjepa2_predictor_20260402_044625_603702`
  compare-generated temporal delta overlays succeeded on the real sample MP4 sweep
- `outputs\ijepa_vs_ijepa_predictor_20260403_034739_499645`
  compare-generated image unique residual overlays and unmatched hotspot summaries succeeded
- `outputs\vjepa2_vs_vjepa2_predictor_20260403_034628_454611`
  compare-generated temporal unique residual overlays and unmatched hotspot summaries succeeded
- `outputs\dino_repr_20260402_043836_173626\overlays`
  layer-wise DINO attention, rollout progression, per-head rollout overlays, and head-by-layer
  rollout progression succeeded

Real I-JEPA note:

- `facebook/ijepa_vith14_1k` weights were downloaded into `.cache\huggingface`
- metadata and weight files are present
- the adapter now preflights the cached checkpoint and blocks early on this Windows host because
  the model is stored as a single safetensors file larger than 2 GB
- override with `allow_unstable_hf_load: true` only on a machine that can tolerate the direct load

## Directory-Based Sample Validation

Mirror the local samples into ignored workspace directories:

```powershell
New-Item -ItemType Directory -Force -Path 'samples\images','samples\videos' | Out-Null
Copy-Item -LiteralPath '.cache\samples\images\daily_013.jpg' -Destination 'samples\images\daily_013.jpg' -Force
Copy-Item -LiteralPath '.cache\samples\videos\1000001212.mp4' -Destination 'samples\videos\1000001212.mp4' -Force
```

Run parallel DINO extracts against the `samples/images` directory:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model dino `
  --ckpt artifacts\model_assets\synthetic_dino\synthetic_dino_teacher_a.ckpt `
  --data samples\images `
  --analysis repr

$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model dino `
  --ckpt artifacts\model_assets\synthetic_dino\synthetic_dino_teacher_b.ckpt `
  --data samples\images `
  --analysis repr
```

Verified DINO output directories:

- `outputs\dino_repr_20260404_003348_612289`
- `outputs\dino_repr_20260404_003348_613289`

Run DINO repr compare on the directory-backed image sample:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a dino `
  --model-b dino `
  --suite repr `
  --run-a outputs\dino_repr_20260404_003348_612289 `
  --run-b outputs\dino_repr_20260404_003348_613289
```

Verified DINO compare output:

- `outputs\dino_vs_dino_repr_20260404_003404_368604`
  sample path resolves to `samples/images/daily_013.jpg`

Run parallel V-JEPA repr extracts with directory-backed video input and config overrides:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa `
  --ckpt artifacts\model_assets\synthetic_vjepa\synthetic_vjepa_base.ckpt `
  --data samples\videos `
  --analysis repr `
  --set temporal_mask_frames=1

$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa `
  --ckpt artifacts\model_assets\synthetic_vjepa\synthetic_vjepa_base.ckpt `
  --data samples\videos `
  --analysis repr `
  --set temporal_mask_frames=2
```

Verified V-JEPA repr output directories:

- `outputs\vjepa_repr_20260404_003459_881248`
- `outputs\vjepa_repr_20260404_003459_622034`

Run V-JEPA repr compare on the directory-backed video sample:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa `
  --model-b vjepa `
  --suite repr `
  --run-a outputs\vjepa_repr_20260404_003459_881248 `
  --run-b outputs\vjepa_repr_20260404_003459_622034
```

Verified V-JEPA repr compare output:

- `outputs\vjepa_vs_vjepa_repr_20260404_003601_926162`
  sample path resolves to `samples/videos/1000001212.mp4`
  video repr compare writes temporal context delta overlays plus layer-wise temporal token
  delta contact sheets

Run-directory collision note:

- parallel DINO extracts with the same stem now land in distinct directories because
  `make_run_dir` retries on `FileExistsError`

## No-Reuse Benchmark Validation

Rebuild the synthetic I-JEPA checkpoint if needed:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' scripts\make_synthetic_ijepa_ckpt.py
```

Run an image-side mask sweep with a no-reuse benchmark baseline:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli sweep-mask `
  --model ijepa `
  --ckpt artifacts\model_assets\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data samples\images `
  --ratios 0.1 0.2 `
  --benchmark-no-reuse
```

Verified image benchmark output:

- `outputs\ijepa_mask_sweep_20260404_020607_335576`
  benchmark section shows `faster_mode_total = no_reuse`
  benchmark section shows `faster_mode_child = primary_reuse`

Run a video-side temporal sweep with a no-reuse benchmark baseline:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli temporal `
  --model vjepa `
  --ckpt artifacts\model_assets\synthetic_vjepa\synthetic_vjepa_base.ckpt `
  --video samples\videos `
  --horizons 1 2 `
  --benchmark-no-reuse
```

Verified video benchmark output:

- `outputs\vjepa_temporal_sweep_20260404_020634_716068`
  benchmark section shows `faster_mode_total = primary_reuse`
  benchmark section shows `faster_mode_child = primary_reuse`

Benchmark interpretation note:

- `total` timing includes one-time preload cost in the primary reused run
- `child` timing isolates the per-child path
- short sweeps can therefore prefer different modes at the two scopes

Run a direct no-reuse image sweep:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli sweep-mask `
  --model ijepa `
  --ckpt artifacts\model_assets\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data samples\images `
  --ratios 0.1 `
  --no-reuse `
  --benchmark-no-reuse
```

Verified no-reuse output:

- `outputs\ijepa_mask_sweep_20260404_021011_296540`
  benchmark section is present with `status = skipped`

## Official V-JEPA 2.1 Validation

Compile after the official-repo adapter updates:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m compileall src
```

Run official `V-JEPA 2.1` `ViT-L/16` repr extract through `.github/vjepa2`:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa21 `
  --model-config configs\model\vjepa21.yaml `
  --ckpt artifacts\model_assets\official_vjepa2\vjepa2_1_vitl_dist_vitG_384.pt `
  --data samples\videos `
  --analysis repr
```

Verified official `V-JEPA 2.1` output:

- `outputs\vjepa21_repr_20260404_043120_164470`
  sample path resolves to `samples\videos\1000001212.mp4`
  checkpoint key resolves to `ema_encoder`
  `token_count = 4032`
  `effective_rank = 520.9337`
  `anisotropy = 0.32695`
  `first_last_linear_cka = 0.70491`

Run the current `V-JEPA 2` baseline with the cached Hugging Face weights:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa2 `
  --ckpt facebook/vjepa2-vitl-fpc64-256 `
  --data samples\videos `
  --analysis repr
```

Verified `V-JEPA 2` baseline output:

- `outputs\vjepa2_repr_20260404_043710_561622`
  sample path resolves to `samples\videos\1000001212.mp4`
  `token_count = 1792`
  `effective_rank = 542.3993`
  `anisotropy = 0.29041`
  `first_last_linear_cka = 0.19230`

Run the first `V-JEPA 2` vs `V-JEPA 2.1` repr compare:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa21 `
  --suite repr `
  --run-a outputs\vjepa2_repr_20260404_043710_561622 `
  --run-b outputs\vjepa21_repr_20260404_043120_164470
```

Verified compare output:

- `outputs\vjepa2_vs_vjepa21_repr_20260404_043930_405387`
  `same_sample_path = true`
  shared scalar deltas were written successfully
  this was the first scalar-only compare baseline before mixed-resolution overlay support landed

Shared metric deltas from the compare run:

- `token_count`: `1792 -> 4032`
- `effective_rank`: `542.3993 -> 520.9337`
- `anisotropy`: `0.29041 -> 0.32695`
- `first_last_linear_cka`: `0.19230 -> 0.70491`

Current official `V-JEPA 2` checkpoint note:

- `artifacts\model_assets\official_vjepa2\vitl.pt` currently fails with
  `PytorchStreamReader failed reading zip archive: failed finding central directory`
- treat that file as corrupted or incomplete
- current project policy accepts the Hugging Face `V-JEPA 2` checkpoint as the baseline path

Run the mixed-resolution compare again after adding the shared resampling rule:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa21 `
  --suite repr `
  --run-a outputs\vjepa2_repr_20260404_043710_561622 `
  --run-b outputs\vjepa21_repr_20260404_043120_164470
```

Verified mixed-resolution compare output:

- `outputs\vjepa2_vs_vjepa21_repr_20260404_050654_081041`
  `same_sample_path = true`
  compare overlay manifest exists
  common render config uses `image_size = 384`, `num_frames = 16`
  context compare uses `resampled_token_norm_delta`
  layer compare uses shared layer ids `5, 11, 17, 23`

Verified mixed-resolution overlay artifacts:

- `outputs\vjepa2_vs_vjepa21_repr_20260404_050654_081041\overlays\context_delta_overlay.png`
- `outputs\vjepa2_vs_vjepa21_repr_20260404_050654_081041\overlays\layer_token_delta_layers_overlay.png`
- `outputs\vjepa2_vs_vjepa21_repr_20260404_050654_081041\overlays\manifest.json`

Run the compare again after adding frame-wise temporal profiles:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa21 `
  --suite repr `
  --run-a outputs\vjepa2_repr_20260404_043710_561622 `
  --run-b outputs\vjepa21_repr_20260404_043120_164470
```

Verified richer mixed-resolution compare output:

- `outputs\vjepa2_vs_vjepa21_repr_20260404_051223_112297`
  `Temporal Context Delta Profile` summary is present
  `Layer-Wise Temporal Token Delta Progression` now includes `peak_abs_delta` and `mean_abs_delta`

Run the compare again after adding `V-JEPA 2 / 2.1`-specific summary sections:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa21 `
  --suite repr `
  --run-a outputs\vjepa2_repr_20260404_043710_561622 `
  --run-b outputs\vjepa21_repr_20260404_043120_164470
```

Verified compare-specific summary output:

- `outputs\vjepa2_vs_vjepa21_repr_20260404_052108_980326`
  `V-JEPA Layout Summary` is present
  `V-JEPA Normalized Metric Deltas` is present
  `V-JEPA Shared Layer Delta Summary` is present
  `metrics.json` now includes `vjepa_effective_rank_per_1k_tokens_*` and shared-layer counts

Run the compare again after adding temporal band summaries:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa21 `
  --suite repr `
  --run-a outputs\vjepa2_repr_20260404_043710_561622 `
  --run-b outputs\vjepa21_repr_20260404_043120_164470
```

Verified temporal-band summary output:

- `outputs\vjepa2_vs_vjepa21_repr_20260404_053307_506400`
  `V-JEPA Temporal Band Summary` is present
  `V-JEPA Shared Layer Band Summary` is present
  `tables.json` now includes `vjepa_temporal_band_rows` and `vjepa_shared_layer_band_rows`

## Resume Recommendation

The next high-value step is deciding whether `V-JEPA 2.1` predictor compare should use a
distillation-space surrogate or remain blocked until a compatible teacher/target path is
available.

## Analysis Support Preflight Validation

Blocked `V-JEPA 2.1` predictor run now fails at preflight with an explicit reason:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa21 `
  --data samples\videos `
  --analysis predictor
```

Verified output:

- `outputs\vjepa21_predictor_20260404_062623_778361`
  `metadata.json` reports `status = blocked`
  `metadata.json` error explains the `1664`-dim predictor vs `1024`-dim encoder-target mismatch
  `manifest.json` now includes an `analysis_support` table

Blocked `training` analysis also now fails at preflight instead of reaching generic empty metrics:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model dino `
  --ckpt outputs\official_dino\dino_deitsmall16_pretrain_backbone.pth `
  --data samples\images `
  --analysis training
```

## Mixed-Resolution Predictor Compare Validation

Create synthetic higher-resolution checkpoints for compare validation:

```powershell
$env:PYTHONPATH='src'
@'
from pathlib import Path
import torch
from jd.backbones import IJEPAImageModel, VJEPAImageModel
from jd.backbones.ijepa_vit import IJEPAConfig
from jd.backbones.vjepa_vit import VJEPAConfig

out_ijepa = Path('artifacts/model_assets/synthetic_ijepa')
out_ijepa.mkdir(parents=True, exist_ok=True)
config_i = IJEPAConfig(image_size=256)
model_i = IJEPAImageModel(config_i).eval()
torch.save({
    'encoder': model_i.context_encoder.module.state_dict(),
    'target_encoder': model_i.target_encoder.module.state_dict(),
    'predictor': model_i.predictor.module.state_dict(),
    'meta': {'source': 'synthetic', 'family': 'ijepa', 'image_size': 256},
}, out_ijepa / 'synthetic_ijepa_256.ckpt')

out_vjepa = Path('artifacts/model_assets/synthetic_vjepa')
out_vjepa.mkdir(parents=True, exist_ok=True)
config_v = VJEPAConfig(image_size=256, num_frames=8)
model_v = VJEPAImageModel(config_v).eval()
torch.save({
    'encoder': model_v.encoder.module.state_dict(),
    'target_encoder': model_v.target_encoder.module.state_dict(),
    'predictor': model_v.predictor.module.state_dict(),
    'meta': {'source': 'synthetic', 'family': 'vjepa', 'image_size': 256, 'num_frames': 8},
}, out_vjepa / 'synthetic_vjepa_256_8.ckpt')
'@ | .\.venv\Scripts\python.exe -
```

Run mixed-resolution image predictor compare:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model ijepa `
  --ckpt artifacts\model_assets\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data samples\images `
  --analysis predictor `
  --set image_size=224

& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model ijepa `
  --ckpt artifacts\model_assets\synthetic_ijepa\synthetic_ijepa_256.ckpt `
  --data samples\images `
  --analysis predictor `
  --set image_size=256

& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a ijepa `
  --model-b ijepa `
  --suite predictor `
  --run-a outputs\ijepa_predictor_20260404_055048_826290 `
  --run-b outputs\ijepa_predictor_20260404_055309_399556
```

Verified image predictor compare output:

- `outputs\ijepa_vs_ijepa_predictor_20260404_055322_896271`
  `predictor_compare_mode = resampled`
  `predictor_resampled_grid_a = 14x14`
  `predictor_resampled_grid_b = 16x16`
  `predictor_resampled_common_grid = 16x16`
  `Predictor Grid Summary` is present in `report.html`

Run mixed-resolution video predictor compare:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa `
  --ckpt artifacts\model_assets\synthetic_vjepa\synthetic_vjepa.ckpt `
  --data samples\videos `
  --analysis predictor `
  --set image_size=224 `
  --set num_frames=4

& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa `
  --ckpt artifacts\model_assets\synthetic_vjepa\synthetic_vjepa_256_8.ckpt `
  --data samples\videos `
  --analysis predictor `
  --set image_size=256 `
  --set num_frames=8

& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa `
  --model-b vjepa `
  --suite predictor `
  --run-a outputs\vjepa_predictor_20260404_055427_771192 `
  --run-b outputs\vjepa_predictor_20260404_055558_061156
```

Verified video predictor compare output:

- `outputs\vjepa_vs_vjepa_predictor_20260404_055705_457318`
  `predictor_compare_mode = resampled`
  `predictor_resampled_grid_a = 4x14x14`
  `predictor_resampled_grid_b = 8x16x16`
  `predictor_resampled_common_grid = 8x16x16`
  `Predictor Temporal Band Summary` is present in `report.html`
  overlay manifest records `compare_mode = resampled` on uncertainty and residual artifacts

## Samples Regression Script Validation

Run the reusable smoke suite:

```powershell
& '.\.venv\Scripts\python.exe' scripts\run_samples_regression.py --suite quick
```

Verified quick suite output:

- `outputs\samples_regression_20260404_202932_120911`
  `summary.json` reports `overall_status = passed`
  `passed = 7`
  includes step logs under `logs\`
  includes child run outputs under `runs\`

Run the compare-focused suite:

```powershell
& '.\.venv\Scripts\python.exe' scripts\run_samples_regression.py --suite compare
```

Verified compare suite output:

- `outputs\samples_regression_20260404_203835_356907`
  `summary.json` reports `overall_status = passed`
  `passed = 9`
  includes mixed-resolution `ijepa`, `vjepa`, and `vjepa2 vs vjepa21` compare validations

## Publication Figure Validation

Regenerate an extract report and confirm publication export:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli report `
  --run outputs\samples_regression_20260404_202932_120911\runs\dino_repr_20260404_202940_388511
```

Verified extract publication output:

- `outputs\samples_regression_20260404_202932_120911\runs\dino_repr_20260404_202940_388511\publication\summary_figure.png`
- `outputs\samples_regression_20260404_202932_120911\runs\dino_repr_20260404_202940_388511\publication\manifest.json`
- `report.html` embeds `Publication Figure`

Run a fresh compare report and confirm compare publication export:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa21 `
  --suite repr `
  --run-a outputs\samples_regression_20260404_202932_120911\runs\vjepa2_repr_20260404_203238_198353 `
  --run-b outputs\samples_regression_20260404_202932_120911\runs\vjepa21_repr_20260404_203516_829689
```

Verified compare publication output:

- `outputs\vjepa2_vs_vjepa21_repr_20260404_220648_210520\publication\compare_figure.png`
- `outputs\vjepa2_vs_vjepa21_repr_20260404_220648_210520\publication\manifest.json`
- `report.html` embeds `Publication Figure`

