# new_onnx/ — PE-Core-L14-336 ONNX re-export (2026-11-30)

Same weights, opset 17 and tensor names as `onnx/`, re-exported from the fixed export script
(`irfanrah/PE_onnx_export`, branch `fix/drop-attn-nan-guard`). Use these for every new engine
build instead of `onnx/` and the top-level `PE-Core-L14-336.onnx`.

One change: the NaN guard traced into every attention block is gone, so TensorRT can fuse
attention. Outputs are bit-identical; the fp16 engine is 1.5x faster at batch 1, 2x at batch 16.

## Files

| file | inputs | outputs |
|---|---|---|
| `PE-Core-L14-336_vision.onnx` | `image` (B, 3, 336, 336) fp32 | `image_features` (B, 1024), L2-normalized |
| `PE-Core-L14-336_text.onnx` | `text` (B, 32) int32 token ids | `text_features` (B, 1024), L2-normalized |
| `PE-Core-L14-336_monolith.onnx` + `.data` | `image`, `text` | `image_features`, `text_features`, `logit_scale` |
| `PE-Core-L14-336_logit_scale.onnx` | none | `logit_scale` (1,) = 100.0 |
| `SHA256SUMS` | | checksums |

Batch axis is dynamic in all graphs. Keep `.onnx` and `.data` of the monolith in the same
directory. Preprocessing is unchanged: resize 336×336, scale to [0, 1], mean 0.5 / std 0.5;
tokenizer context length 32.

## Old `onnx/` folder, for reference

| old file | state |
|---|---|
| `_vision.onnx` | batch pinned to 1 (TensorRT cannot build batch > 1), output not normalized |
| `_vision_dynamic.onnx` | dynamic, normalized, NaN guard in 25 attention sites; byte-identical to top-level `PE-Core-L14-336.onnx` |
| `_text.onnx` | dynamic, normalized, NaN guard in 24 layers |
| `_monolith.onnx` + `.data` | batch pinned to 1, NaN guard in 49 sites; `.data` byte-identical to the new one |

## Why

**2025.** `F.scaled_dot_product_attention` and the einops reshapes in PE did not trace to a usable
ONNX graph, so the export used a hand-written attention (MatMul → Softmax → MatMul) that also
carried `masked_fill(isnan(attn_probs), 0)` as a safety line. Traced, that line becomes
`IsNaN → Cast → Where` after every Softmax. TensorRT fuses attention only on a clean
`MatMul → Softmax → MatMul` chain, so every transformer block ran unfused with the full
(B, 16, 577, 577) attention matrix round-tripping through GPU memory.

**Q4 2026.** The guard is unnecessary: softmax gives NaN only for an all −inf row, which PE never
builds (no mask in the vision tower; the text mask always keeps the diagonal). The export drops
that line and nothing else (opset 17, legacy tracer, torch 2.2.0 / onnx 1.18.0).

## Measured (H100, TensorRT 10.14, fp16, profile 1 / 4 / 16)

| | old `_vision_dynamic` | new `_vision` |
|---|---|---|
| ONNX nodes / `IsNaN` | 6867 / 25 | 6767 / 0 |
| engine layers / fused MHA | 355 / 1 | 211 / 25 |
| GPU time batch 1 / 4 / 16 | 4.58 / 9.17 / 40.9 ms | 3.11 / 5.46 / 20.3 ms |

Parity, vision tower, old vs new:

| image set | onnxruntime fp32 | TensorRT fp16, old vs new engine | TensorRT vs fp32, old / new |
|---|---|---|---|
| COCO, 200 | bit-identical | cos min 0.99988, MSE 4.7e-08 | cos min 0.99927 / 0.99924 |
| PIA CCTV, 200 (7 classes) | bit-identical | cos min 0.99954, MSE 9.0e-08 | cos min 0.99944 / 0.99945 |
| synthetic, 64 | bit-identical | cos min 0.99997, MSE 1.8e-08 | cos min 0.99994 / 0.99995 |

No NaN/Inf. The two engines are closer to each other than to fp32: the residual is fp16 kernel
ordering, not the removed guard. Logs: `parity_eval_2026-11-30.log`, `NAN_GUARD_AB_2026-11-30.md`
in the export repo.

## Building an engine

```
trtexec --onnx=new_onnx/PE-Core-L14-336_vision.onnx \
        --saveEngine=PE-Core-L14-336_vision_dynamic.engine --fp16 \
        --minShapes=image:1x3x336x336 --optShapes=image:4x3x336x336 --maxShapes=image:16x3x336x336
```

Raise `--maxShapes` for modules that batch many crops. Build on the target machine; engines are
not portable across TensorRT versions or GPUs. Tensor names and shapes match the old files, so
Product-AI-mono modules only need to point at the new path and rebuild.
