# INT8 FT-PE: quantizing `out_proj`, and the batch-size sweep (H100, TensorRT 10.14, 2026-12-01)

## 1. Why `out_proj` was never quantized

modelopt 0.37 expands every name in `nodes_to_exclude` with `re.match(pattern, node.name)`, an
unanchored prefix match. `--disable_mha_qdq` adds the two attention batch-matmuls by name; PE's
BMM1 is `/visual/transformer/resblocks.N/attn/MatMul`, and that prefix also matches
`.../attn/MatMul_1` (BMM2, intended) and `.../attn/MatMul_2` = `out_proj`. So the 24 `out_proj`
GEMMs were excluded by accident. Fix: `src/int8/convert.py --quantize-out-proj` (runner flag
`--exact-node-names`: a pattern that is itself a node name matches only that node). Everything
else is unchanged: same calibration tensor (`calib_pe_int8_bench_val_f6_96.npy`), same CRL graph,
same `max` calibration, same exclusions. 151 nodes quantized instead of 127.

Run in a separate folder, `output/int8/mrg_b33f33a33_oproj/` (deployed folder untouched).

## 2. Result at the deployment contract (static BT 12)

| | deployed (`out_proj` fp16) | `out_proj` INT8 |
|---|---|---|
| gate real: cos_video / mse_video | 0.99809 / 3.73e-06 | 0.99807 / 3.76e-06 |
| gate random: cos_video / mse_video | 0.99636 / 7.11e-06 | 0.99640 / 7.04e-06 |
| gate | PASS | PASS |
| engine layers | 235 | 282 |
| GPU time, 5 interleaved isolated rounds (median / min) | 10.78 / 10.74 ms | 11.33 / 11.29 ms |
| BF16 reference engine, same session | 14.15 / 13.99 ms | |

Accuracy is identical; the engine is **5 % slower**. Per-layer profile (trtexec `--dumpProfile`,
sum of layer times, so absolute values exceed the end-to-end 10.8 / 11.3 ms):

| kernel family | deployed | `out_proj` INT8 | delta |
|---|---|---|---|
| elementwise / LayerNorm / RoPE (myelin) | 5.26 ms (106) | 8.30 ms (153) | +3.04 |
| fused MHA | 2.27 ms (24) | 2.55 ms (24) | +0.28 |
| attn `out_proj` GEMM | 0.92 ms fp16 (24) | 1.26 ms int8 (24) | +0.35 |
| mlp c_fc / c_proj / qkv GEMM (unchanged graph) | 6.01 ms | 4.63 ms | −1.38 (run-to-run tactic noise) |
| total | 14.70 ms (235) | 16.98 ms (282) | +2.29 |

What happened: the fused-MHA output `(BT, 16, 577, 64)` used to flow Transpose → Reshape straight
into the fp16 `out_proj` GEMM, with the reshuffle fused into the GEMM prologue. With Q/DQ on that
tensor TensorRT has to materialise a separate quantize kernel per layer
(`__myl_MulMinMaxRounCastReshTran`, 24 new layers, 0.2–0.35 ms each) plus a second small cast,
and the INT8 GEMM with per-tensor requant is not faster than the fp16 GEMM at M = 6924,
N = K = 1024. The only way the INT8 `out_proj` could pay off is an fMHA kernel that emits INT8
directly, which TensorRT provides only for sequence lengths ≤ 512 (PE has 577 tokens).

**Decision: keep `out_proj` in fp16. The deployed engine stays.** The flag remains in the
pipeline (default off) with this measurement recorded in `src/int8/README.md`.

Side finding: production's vendored `_make_axis0_dynamic` (`src/int8/axis0.py`) rewrites nothing
on modelopt output, because modelopt emits Reshape shapes as `Constant` nodes, which
onnx-graphsurgeon imports as Variables, not `gs.Constant`. That is why every INT8 engine's profile
collapses to 12/12/12. `make_batch_dynamic.py` in this repo rewrites the proto directly and gives
a truly dynamic INT8 graph (used for the sweep below; not a change to the deployed engine).

## 3. Batch-size sweep

See section 3 below (filled after the sweep).
