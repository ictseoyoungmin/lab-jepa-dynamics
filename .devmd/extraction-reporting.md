# Extraction And Reporting Notes

## Extract Runner Target Layout

Each extract run should create a unique directory:

```text
outputs/
  dino_repr_YYYYMMDD_HHMMSS_microseconds/
    manifest.json
    metadata.json
    metrics.json
    tensors.pt
    report.html
```

## Minimal Artifact Contract

- `manifest.json`
  command-level inputs and capability summary
- `metadata.json`
  sample path, tensor shapes, model details, warnings
- `metrics.json`
  scalar or list-based summaries for the selected suite
- `tensors.pt`
  raw dumped tensors for later visualization
- `report.html`
  self-contained lightweight run summary

Sweep runs now create a parent directory plus child extract runs:

```text
outputs/
  vjepa2_temporal_sweep_YYYYMMDD_HHMMSS_microseconds/
    manifest.json
    metadata.json
    metrics.json
    report.html
    runs/
      vjepa2_predictor_horizon_2_.../
      vjepa2_predictor_horizon_4_.../
      vjepa2_predictor_horizon_8_.../
```

Compare runs now create a sibling directory with scalar deltas, detailed tables, and compare
overlays when available:

```text
outputs/
  ijepa_vs_ijepa_predictor_YYYYMMDD_HHMMSS_microseconds/
    manifest.json
    metadata.json
    metrics.json
    tables.json
    report.html
    overlays/
      manifest.json
      uncertainty_delta_overlay.png
      residual_delta_overlay.png
      ...
```

## First Supported Data Formats

- `.pt`
  Preferred for early verification because it only needs `torch`
- `.npy`
  Good fallback once `numpy` is installed
- `.png`, `.jpg`, `.jpeg`
  Optional once `Pillow` is installed
- `.mp4`, `.mov`, `.avi`, `.webm`, `.mkv`
  Supported through `imageio` plus `imageio-ffmpeg`; video files are uniformly sampled to the
  adapter `num_frames` when that config key is present

## Reporting Scope

The first HTML report does not need plots.
It only needs:

- run summary
- capability summary
- tensor shape table
- metric table
- file list

Plots can be added after a stable artifact contract exists.

The current report renderer also shows sweep child-run tables when `metadata.json` contains
`runs`.

## Overlay Contract

If an extract run contains both `metadata.json` and `tensors.pt`, `jd report --run ...` now also
rebuilds overlay artifacts under `overlays/`.

Current overlay outputs:

- `input_preview.png`
- `uncertainty_overlay.png`
- `uncertainty_heatmap.png`
- `mask_overlay.png`
- `attention_overlay.png`
- `attention_heatmap.png`
- `attention_rollout_overlay.png`
- `attention_rollout_heatmap.png`
- `attention_heads_heatmap.png`
- `attention_heads_overlay.png`

The report embeds these automatically when present.
When overlay manifests contain summary tables, the report also renders them under
`Overlay Summaries`.

Current summary-table outputs can include:

- top uncertainty patches
- top residual target tokens
- top temporal uncertainty hotspots
- top temporal residual tokens
- top attention patches
- top attention rollout patches
- attention head ranking

Compare summary-table outputs can include:

- top uncertainty deltas
- top residual deltas
- top temporal uncertainty deltas
- top temporal residual deltas
- top patch token deltas
- top CLS attention deltas
- top attention rollout deltas
