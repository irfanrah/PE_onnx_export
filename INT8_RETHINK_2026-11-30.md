# Why INT8 FT-PE gains little, and what the guard fix does not touch (2026-11-30)

Deployed engine: `output/int8/mrg_b33f33a33/engines/int8_sigma2_5_max_fp16_bt12_p1-12-16.engine`
(strongly typed, static BT 12, TensorRT 10.14, H100). Same graph rebuilt with detailed profiling to
read per-layer datatypes and kernels (`scratchpad/int8_detailed.layers.json`).

## Like-for-like at 12 frames (trtexec median GPU compute, not profiled)

| engine | ms | fr/s | vs fp16 FT_PE |
|---|---|---|---|
| base PE old export (guard, unfused) | 31.30 | 383 | 0.48x |
| base PE new export (`new_onnx/`) | 15.37 | 781 | 0.99x |
| FT_PE fp16 (HF file, already fused) | 15.16 | 792 | 1.00x |
| FT_PE BF16 reference (pipeline) | 14.19 | 846 | 1.07x |
| FT_PE INT8 (deployed) | 10.65 | 1127 | 1.42x |

## What the INT8 engine actually runs (235 layers)

| kernel family | layers | datatypes | profiled time share |
|---|---|---|---|
| INT8 GEMM, int8 in → fp16 out (q/k/v_proj, mlp c_proj, pool) | 53 | Int8 → Half | 26.0 % |
| INT8 GEMM, int8 in → int8 out (mlp c_fc + fused GELU) | 25 | Int8 → Int8 | 17.3 % |
| fp16 GEMM: attention `out_proj` (24) + attn-pool | 25 | Half → Half | 6.0 % |
| fused multi-head attention (`_gemm_mha_v2`) | 25 | Half | 14.4 % |
| elementwise: RoPE rotate-half, LayerNorm, residual adds, casts | 106 | Half | 35.6 % |

So 43 % of the time is already INT8 tensor-core GEMM (1.6x faster than the same GEMMs in fp16),
and 57 % is work INT8 does not touch: attention stays fp16 (sequence 577 tokens is above the
fused-MHA INT8 limit of 512, and `--disable_mha_qdq` keeps the chain fusable), RoPE/LayerNorm/
residuals are memory-bound fp16 kernels, and `out_proj` was swallowed by the MHA exclusion
pattern and left in fp16. Amdahl: with GEMM at 1.6x on 50 % of the work the whole-engine ceiling
is about 1.45x, and the engine is at 1.42x.

## Why the NaN-guard fix is irrelevant here

The INT8 pipeline exports from the trainer's PE (stock `scaled_dot_product_attention`), so its
FP32 graph never had `IsNaN/Where` nodes; all 25 attention sites were fused from the first build.
The fix only matters for engines built from the export repo's base-PE files (`onnx/`), which it
takes from 1 fused site to 25 (2.0x at 12 frames, see table).

## What could still move INT8 (in order of expected gain)

1. **Quantize `out_proj`** (24 GEMMs, 1024×1024, 6 % of time at fp16): re-run modelopt PTQ with
   the existing calibration set but without letting `--disable_mha_qdq` exclude `attn/MatMul_2`
   (name it in `--nodes_to_include`, or exclude only the two BMMs by name). Expected 2–3 % of
   engine time. Must pass the existing cos ≥ 0.9977 gate; no new calibration data needed.
2. **RoPE kernels** (largest single non-GEMM kernels, ~0.5 ms each on the first layers): the
   rotate-half is Slice/Neg/Concat/Mul/Add on (BT, 16, 577, 64) tensors, memory-bound. Exporting
   with cos/sin tables as constants is already the case; the remaining option is a plugin or a
   different rope formulation, which is a research change, not a conversion flag.
3. **INT8/FP8 attention**: not available for 577 tokens on TensorRT 10.14 INT8 fused MHA; FP8 MHA
   exists only on Hopper and the production target (A6000 folder on HF) is Ampere.
4. **Larger BT**: INT8 GEMM efficiency improves with rows, but BT 12 is the deployment contract.

Bottom line: the deployed INT8 engine is within ~2 % of what INT8 can give this graph; the one
cheap item is (1). The 2x lever found this week belongs to the base-PE modules, not to FT-PE.
