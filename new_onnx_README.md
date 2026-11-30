# new_onnx/ — PE-Core-L14-336 ONNX re-export (2026-11-30)

Same weights, same opset, same input/output contract as the files in `onnx/`, re-exported from
the fixed export script so that TensorRT can fuse attention. Use these instead of `onnx/` and
the top-level `PE-Core-L14-336.onnx` for every new engine build.

## Files

| file | inputs | outputs | notes |
|---|---|---|---|
| `PE-Core-L14-336_vision.onnx` | `image` (B, 3, 336, 336) fp32 | `image_features` (B, 1024), L2-normalized | vision tower + attention pool; batch axis dynamic |
| `PE-Core-L14-336_text.onnx` | `text` (B, 32) int32 token ids | `text_features` (B, 1024), L2-normalized | text tower |
| `PE-Core-L14-336_monolith.onnx` + `.data` | `image`, `text` | `image_features`, `text_features`, `logit_scale` | full CLIP in one graph; weights in the `.data` sidecar (must sit next to the `.onnx`) |
| `PE-Core-L14-336_logit_scale.onnx` | none | `logit_scale` (1,) | exp(logit_scale) = 100.0 |

Preprocessing is unchanged: resize to 336×336, scale to [0, 1], normalize with mean 0.5 / std 0.5
(`core.vision_encoder.transforms.get_image_transform`), tokenizer context length 32.

## Why this folder exists

**2025 (files in `onnx/`).** When PE was first exported, two parts of the model did not trace to a
usable ONNX graph: `F.scaled_dot_product_attention` and the einops `rearrange` calls inside
attention (the legacy exporter froze the trace batch into the Reshape nodes). The export repo
therefore vendored a patched `perception_models` with a hand-written attention
(`core/utils.manual_scaled_dot_product_attention`: MatMul → Softmax → MatMul) and explicit
`view`/`permute` reshapes. That hand-written attention also carried a safety line,
`attn_probs.masked_fill(torch.isnan(attn_probs), 0)`, added to stop NaNs from propagating.

**What that line costs.** In the traced graph it becomes `IsNaN → Cast → Where` after every
Softmax, in all 25 attention sites of the vision tower and all 24 of the text tower. TensorRT only
fuses attention when it sees a clean `MatMul → Softmax → MatMul` chain, so with the guard in
place it fused attention in the attention pool only. Every transformer block instead ran as separate
kernels with the full (B, 16, 577, 577) attention matrix written to and read from memory.

**2026 (this folder).** The guard is not needed: softmax only produces NaN when a whole row is
−inf, and PE never builds such a row (the vision tower has no mask, the text causal/cls mask
always keeps the diagonal). The export script now drops it
(`irfanrah/PE_onnx_export`, branch `fix/drop-attn-nan-guard`). Everything else in the export is
identical: opset 17, legacy tracer, torch 2.2.0 / onnx 1.18.0 (the repo's `env.yml`), dynamic
batch axis, L2-normalized outputs. The ONNX outputs are bit-identical to the old files; only the
graph shape changed, and TensorRT now fuses all 25 attention sites.

## Measured difference (H100, TensorRT 10.14, fp16, profile 1/4/16)

| | old (`onnx/`) | new (`new_onnx/`) |
|---|---|---|
| vision graph nodes | 6867 | 6767 |
| `IsNaN` / `Where` nodes (vision) | 25 / 30 | 0 / 5 |
| engine layers | 355 | 211 |
| fused MHA layers | 1 | 25 |
| GPU time, batch 1 | 4.58 ms | 3.11 ms |
| GPU time, batch 4 | 9.17 ms | 5.46 ms |
| GPU time, batch 16 | 40.9 ms | 20.3 ms |

Output parity, old vs new (vision tower):

| image set | onnxruntime fp32, old vs new | TensorRT fp16, old vs new engine | TensorRT fp16 vs fp32 ONNX (old engine / new engine) |
|---|---|---|---|
| COCO (200 images) | bit-identical (MSE 0) | cos min 0.99988, mean 0.99998; MSE mean 4.7e-08 | cos min 0.99927 / 0.99924 |
| PIA CCTV frames (200, 7 classes) | bit-identical (MSE 0) | cos min 0.99954, mean 0.99995; MSE mean 9.0e-08 | cos min 0.99944 / 0.99945 |
| synthetic (64: uniform / gaussian noise, flat colours, checkerboards) | bit-identical (MSE 0) | cos min 0.99997, mean 0.99999; MSE mean 1.8e-08 | cos min 0.99994 / 0.99995 |

No NaN or Inf in any output. The old and new engines differ from each other by less than either
differs from fp32: the gap is fp16 kernel ordering, not the removed guard. Full log:
`parity_eval_2026-11-30.log` in the export repo.

## Building an engine

```
trtexec --onnx=new_onnx/PE-Core-L14-336_vision.onnx --saveEngine=PE-Core-L14-336_vision_dynamic.engine --fp16 \
  --minShapes=image:1x3x336x336 --optShapes=image:4x3x336x336 --maxShapes=image:16x3x336x336
```

Engines are not portable across TensorRT versions or GPU generations; build on the target machine.
