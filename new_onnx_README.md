# new_onnx/ — PE-Core-L14-336 ONNX re-export (2026-11-30)

Same weights (`PE-Core-L14-336.pt` in this repo, Meta's release), same opset 17, same
input/output names as `onnx/`, re-exported from the fixed export script
(`irfanrah/PE_onnx_export`, branch `fix/drop-attn-nan-guard`). Use these for every new engine
build instead of `onnx/` and the top-level `PE-Core-L14-336.onnx`.

What changed, in one line: the per-layer NaN guard that was traced into every attention block is
gone, so TensorRT can now fuse attention. ONNX outputs are bit-identical to the old files; the
fp16 TensorRT engine runs 1.5x faster at batch 1 and 2x faster at batch 16.

## Files

| file | inputs | outputs | notes |
|---|---|---|---|
| `PE-Core-L14-336_vision.onnx` | `image` (B, 3, 336, 336) fp32 | `image_features` (B, 1024), **L2-normalized** | vision tower + attention pool; batch axis dynamic (built and tested at 1 / 4 / 16) |
| `PE-Core-L14-336_text.onnx` | `text` (B, 32) int32 token ids | `text_features` (B, 1024), **L2-normalized** | text tower; batch axis dynamic |
| `PE-Core-L14-336_monolith.onnx` + `PE-Core-L14-336_monolith.data` | `image`, `text` | `image_features`, `text_features`, `logit_scale` | full CLIP in one graph, dynamic batch; weights live in the `.data` sidecar, keep both files in the same directory |
| `PE-Core-L14-336_logit_scale.onnx` | none | `logit_scale` (1,) | exp(logit_scale) = 100.0 |
| `SHA256SUMS` | | | checksums of the files above |

Preprocessing is unchanged: resize to 336×336, scale to [0, 1], normalize with mean 0.5 / std 0.5
(`core.vision_encoder.transforms.get_image_transform`); tokenizer context length 32
(`get_text_tokenizer`).

## What is in the old `onnx/` folder, for reference

All five old files were exported with torch 2.8.0 and the same script lineage, at different
commits:

| old file | state |
|---|---|
| `onnx/PE-Core-L14-336_vision.onnx` | earliest export: batch **pinned to 1** inside attention (242 Reshape nodes with constant shapes, so TensorRT cannot build batch > 1), output **not L2-normalized** |
| `onnx/PE-Core-L14-336_vision_dynamic.onnx` | later export: dynamic batch, normalized output, NaN guard in all 25 attention sites. Byte-identical to the top-level `PE-Core-L14-336.onnx` (same SHA-256) |
| `onnx/PE-Core-L14-336_text.onnx` | dynamic batch, normalized, NaN guard in all 24 layers |
| `onnx/PE-Core-L14-336_monolith.onnx` + `.data` | earliest-style export: batch pinned to 1 in both towers (194 pinned Reshape nodes), NaN guard in all 49 attention sites. The `.data` sidecar is byte-identical to the new one (same weights) |
| `onnx/PE-Core-L14-336_logit_scale.onnx` | unchanged function |

## Why the re-export was needed

**2025.** When PE was first converted, `F.scaled_dot_product_attention` and the einops
`rearrange` calls inside attention did not trace to a usable ONNX graph (the legacy exporter froze
the trace batch into the Reshape nodes, which is the batch-pinned `onnx/*_vision.onnx` above).
The export repo therefore vendored a patched `perception_models` with a hand-written attention
(`core/utils.manual_scaled_dot_product_attention`: MatMul → scale → Softmax → MatMul) and explicit
`view`/`permute` reshapes. The hand-written attention also carried a safety line,
`attn_probs.masked_fill(torch.isnan(attn_probs), 0)`, meant to stop NaNs from propagating.

**What that line costs.** Traced, it becomes `IsNaN → Cast → Where` after every Softmax: 25 times
in the vision tower, 24 times in the text tower. TensorRT fuses attention only when it sees a clean
`MatMul → Softmax → MatMul` chain, so with the guard in place it fused attention in the attention
pool only. Each of the 24 transformer blocks ran as separate kernels with the full
(B, 16, 577, 577) attention matrix written to and read back from GPU memory.

**Q4 2026.** The guard is provably unnecessary: softmax yields NaN only when a whole row is −inf, and
PE never builds such a row (the vision tower has no mask; the text causal/cls mask always keeps the
diagonal). The export script now drops that line and nothing else. Everything else is as before:
opset 17, legacy TorchScript tracer, dynamic batch axis, L2-normalized outputs. The new files were
exported with the repo's pinned environment (torch 2.2.0, onnx 1.18.0); the resulting outputs are
bit-identical to `onnx/PE-Core-L14-336_vision_dynamic.onnx` on real images.

## Measured difference (H100, TensorRT 10.14, fp16, profile min 1 / opt 4 / max 16)

| | old (`vision_dynamic`) | new (`new_onnx/..._vision`) |
|---|---|---|
| ONNX nodes | 6867 | 6767 |
| `IsNaN` / `Where` nodes | 25 / 30 | 0 / 5 |
| TensorRT engine layers | 355 | 211 |
| fused MHA layers | 1 | 25 |
| GPU time, batch 1 | 4.58 ms | 3.11 ms |
| GPU time, batch 4 | 9.17 ms | 5.46 ms |
| GPU time, batch 16 | 40.9 ms | 20.3 ms |

Output parity of the vision tower, old vs new:

| image set | onnxruntime fp32, old vs new | TensorRT fp16, old engine vs new engine | TensorRT fp16 vs fp32 ONNX, old / new engine |
|---|---|---|---|
| COCO (200 images) | bit-identical (MSE 0) | cos min 0.99988, mean 0.99998; MSE mean 4.7e-08 | cos min 0.99927 / 0.99924 |
| PIA CCTV frames (200, 7 event classes) | bit-identical (MSE 0) | cos min 0.99954, mean 0.99995; MSE mean 9.0e-08 | cos min 0.99944 / 0.99945 |
| synthetic (64: uniform / gaussian noise, flat colours, checkerboards) | bit-identical (MSE 0) | cos min 0.99997, mean 0.99999; MSE mean 1.8e-08 | cos min 0.99994 / 0.99995 |

No NaN or Inf in any output. The old and new engines are closer to each other than either is to
fp32, so the remaining gap is fp16 kernel ordering, not the removed guard. Scripts and full logs:
`compare_old_new.py`, `parity_eval.py`, `parity_eval_2026-11-30.log`, `NAN_GUARD_AB_2026-11-30.md`
in the export repo.

## Building an engine

```
trtexec --onnx=new_onnx/PE-Core-L14-336_vision.onnx \
        --saveEngine=PE-Core-L14-336_vision_dynamic.engine --fp16 \
        --minShapes=image:1x3x336x336 --optShapes=image:4x3x336x336 --maxShapes=image:16x3x336x336
```

Raise `--maxShapes` for modules that batch many person crops (e.g. 32 or 128); the graph is
fully dynamic on axis 0. Engines are not portable across TensorRT versions or GPU generations,
so build on the target machine. Modules in Product-AI-mono that build from
`PE-Core-L14-336_vision_dynamic.onnx` or `PE-Core-L14-336.onnx` should point at
`new_onnx/PE-Core-L14-336_vision.onnx` and rebuild; no code change is needed, the tensor names
and shapes are the same.
