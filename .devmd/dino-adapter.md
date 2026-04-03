# DINO Adapter Notes

## Goal

Support a practical DINO-style frozen checkpoint path without forking an official training repo.

## Strategy

Implement a local ViT inference backbone that is close enough to standard DINO-style weight names:

- `patch_embed.proj.*`
- `cls_token`
- `pos_embed`
- `blocks.{i}.norm1.*`
- `blocks.{i}.attn.qkv.*`
- `blocks.{i}.attn.proj.*`
- `blocks.{i}.norm2.*`
- `blocks.{i}.mlp.fc1.*`
- `blocks.{i}.mlp.fc2.*`
- `norm.*`

## Loader Heuristics

Checkpoint extraction should try these sources in order:

1. `teacher`
2. `student`
3. `state_dict`
4. root dict if it already looks like a tensor state dict

Then strip common prefixes:

- `module.`
- `backbone.`
- `student.`
- `teacher.`

Ignore head-like keys for frozen feature extraction:

- `head.*`
- `last_layer.*`
- `projection_head.*`

## Observation Units For DINO

- `context`
  Final token grid after encoder norm.
- `layer_tokens`
  Stacked token tensors across blocks.
- `attention`
  Per-block self-attention maps.
- `teacher_outputs`
  For frozen checkpoint analysis this can be the final CLS token or head output if available.

## Verification Path

Because no official checkpoint is currently bundled, the shortest validation loop is:

1. instantiate the local DINO ViT
2. save a synthetic checkpoint
3. save a synthetic input tensor
4. run `jd extract --model dino ...`
5. inspect `manifest.json`, `metadata.json`, `metrics.json`, `report.html`

