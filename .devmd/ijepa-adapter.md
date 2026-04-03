# I-JEPA Adapter Notes

## Goal

Provide a frozen-checkpoint image JEPA path that exposes:

- masked context tokens
- masked target tokens
- predictor output
- residual tokens
- uncertainty map

## Current Synthetic Design

The current local path uses:

- ViT-like context encoder
- ViT-like target encoder
- lightweight predictor conditioned on context summary plus target patch position

This is enough to validate the extraction contract and mask-response outputs even before
real I-JEPA checkpoint compatibility is tuned.

## Real Hugging Face Path

- Config default source: `facebook/ijepa_vith14_1k`
- Cache root: `.cache/huggingface`
- `jd extract --model ijepa ...` can now resolve the checkpoint source from config without
  an explicit `--ckpt`
- HF loading knobs are wired through config:
  - `torch_dtype`
  - `hf_device_map`
  - `hf_max_memory`
  - `hf_offload_folder`
  - `hf_offload_state_dict`
  - `allow_unstable_hf_load`

## Windows Guard

The cached official I-JEPA checkpoint currently lands as a single safetensors file larger than
2 GB. On this Windows host, attempting the direct HF load can hard-abort before Python can write
blocked metadata. The adapter now preflights that case and returns a controlled blocked run unless
`allow_unstable_hf_load: true` is explicitly set.

## Checkpoint Expectations

Supported checkpoint layouts:

1. nested dicts:
   - `encoder`
   - `target_encoder`
   - `predictor`
2. root `state_dict` with prefixed keys:
   - `encoder.*`
   - `target_encoder.*`
   - `predictor.*`

## Observation Units

- `context`
  masked context patch tokens
- `layer_tokens`
  layer-wise context patch tokens
- `target`
  target encoder embeddings for the masked patch set
- `prediction`
  predictor output for the masked patch set
- `residual`
  prediction minus target
- `uncertainty_map`
  residual norm scattered back onto the patch grid
- `mask_map`
  boolean patch mask

## Resume Recommendation

The real Hugging Face weights are already cached and now fail gracefully on this host. The next
task is either:

- move the validation to a larger machine and set `allow_unstable_hf_load: true`, or
- convert the checkpoint/runtime path so the large single-file safetensors load is no longer the
  limiting factor
