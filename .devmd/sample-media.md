# Sample Media Notes

## Current Local Samples

The repository now has local example media under:

```text
samples/
  images/
    daily_013.jpg
  videos/
    1000001212.mp4
```

These files are local mirrors of `.cache/samples/...` and are ignored by git so the workspace can
use short stable paths in commands without checking media into the repository.

## Intended Usage

- `daily_013.jpg`
  quick image-side validation for DINO or synthetic I-JEPA
- `1000001212.mp4`
  real video-path validation for V-JEPA2 extract, report, temporal sweep, and compare

## Loader Behavior

- image files are resized to adapter `image_size`
- video files are decoded through `imageio` + `imageio-ffmpeg`
- video frames are uniformly sampled to adapter `num_frames`
- no explicit trimming step is required for the current `58s / ~15MB` sample because the loader
  subsamples directly

## Verified Commands

Image:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli extract `
  --model dino `
  --ckpt outputs\official_dino\dino_deitsmall16_pretrain_backbone.pth `
  --data samples\images `
  --analysis repr
```

Video:

```powershell
$env:PYTHONPATH='src'
$env:HF_HOME='c:\Users\15ffg\Desktop\Lab\JEPA\.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
& '.\.venv\Scripts\python.exe' -m jd.cli temporal `
  --model vjepa2 `
  --video samples\videos `
  --horizons 2 4 8
```

Compare on the real sample video:

```powershell
$env:PYTHONPATH='src'
& '.\.venv\Scripts\python.exe' -m jd.cli compare `
  --model-a vjepa2 `
  --model-b vjepa2 `
  --suite predictor `
  --run-a outputs\vjepa2_temporal_sweep_20260402_043836_173626\runs\vjepa2_predictor_horizon_4_20260402_044135_044813 `
  --run-b outputs\vjepa2_temporal_sweep_20260402_043836_173626\runs\vjepa2_predictor_horizon_8_20260402_044401_184104
```

## Verified Outputs

- `outputs\dino_repr_20260402_043836_173626`
- `outputs\vjepa2_temporal_sweep_20260402_043836_173626`
- `outputs\vjepa2_vs_vjepa2_predictor_20260402_044625_603702`
- `outputs\dino_vs_dino_repr_20260404_003404_368604`
- `outputs\vjepa_vs_vjepa_repr_20260404_003601_926162`
