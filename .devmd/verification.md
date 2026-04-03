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
  --ckpt outputs\synthetic_dino\synthetic_dino_teacher.ckpt `
  --data outputs\synthetic_dino\sample_input.pt `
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
  --data outputs\synthetic_dino\sample_input.pt `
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
  --ckpt outputs\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data outputs\synthetic_ijepa\sample_input.pt `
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
  --ckpt outputs\synthetic_vjepa\synthetic_vjepa.ckpt `
  --data outputs\synthetic_vjepa\sample_video.pt `
  --analysis predictor
```

Run real V-JEPA2 extract from Hugging Face cache:

```powershell
$env:PYTHONPATH='src'
$env:HF_HOME='c:\Users\15ffg\Desktop\Lab\JEPA\.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model vjepa2 `
  --data outputs\synthetic_vjepa\sample_video.pt `
  --analysis predictor
```

Run executable I-JEPA mask sweep:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli sweep-mask `
  --model ijepa `
  --ckpt outputs\synthetic_ijepa\synthetic_ijepa.ckpt `
  --data outputs\synthetic_ijepa\sample_input.pt `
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

Run real I-JEPA cache-backed extract and confirm graceful blocked metadata:

```powershell
$env:PYTHONPATH='src'
$env:HF_HOME='c:\Users\15ffg\Desktop\Lab\JEPA\.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model ijepa `
  --data outputs\synthetic_ijepa\sample_input.pt `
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
- `outputs\vjepa2_temporal_sweep_20260330_040933_980746`
  executable V-JEPA2 temporal sweep succeeded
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
  layer-wise DINO attention, rollout progression, and per-head rollout overlays succeeded

Real I-JEPA note:

- `facebook/ijepa_vith14_1k` weights were downloaded into `.cache\huggingface`
- metadata and weight files are present
- the adapter now preflights the cached checkpoint and blocks early on this Windows host because
  the model is stored as a single safetensors file larger than 2 GB
- override with `allow_unstable_hf_load: true` only on a machine that can tolerate the direct load

## Resume Recommendation

The next high-value step is solving real I-JEPA runtime loading on a larger host, then pushing the
current static compare overlays toward deeper DINO head/layer browsing, richer unmatched-position
summaries, or interactive playback.
