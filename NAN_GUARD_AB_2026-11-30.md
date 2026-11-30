# NaN-guard removal: old vs new export, A/B on H100 (TensorRT 10.14, fp16, 2026-11-30)

Weights: Meta `facebook/PE-Core-L14-336` (public). Pinned env from env.yml (torch 2.2.0, onnx 1.18).
Old = b999db8 (`masked_fill(isnan)` after every softmax); new = fix/drop-attn-nan-guard.

| graph (opset 17)     | nodes | IsNaN | Where | ORT fp32 output vs old |
|----------------------|------:|------:|------:|------------------------|
| vision old / new     | 6867 / 6767 | 25 / 0 | 30 / 5 | bit-identical (batch 1 and 4) |
| text   old / new     | 4282 / 4186 | 24 / 0 | 48 / 24 | bit-identical |

TensorRT vision engine, profile 1/4/16 (run.sh), `--fp16`:

| engine | layers | fused MHA layers (`_gemm_mha`) | batch 1 | batch 4 | batch 16 |
|--------|-------:|------:|--------:|--------:|---------:|
| old    | 355 | 1 (attn pool only) | 4.58 ms | 9.17 ms | 40.9 ms |
| new    | 211 | 25 | 3.11 ms | 5.46 ms | 20.3 ms |

GPU compute median per trtexec. Outputs: cos(old_trt, new_trt) 0.99998–0.99999, both 0.99994–0.99997
against fp32 onnxruntime; the difference is fp16 kernel ordering, not the removed guard.
Scripts: `compare_old_new.py`, `build_trt_ab.sh` (engines/logs under trt_ab/, not committed). New files staged in `new_onnx/`.
