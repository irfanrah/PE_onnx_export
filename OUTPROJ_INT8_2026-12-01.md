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
collapses to 12/12/12. `batch_dynamic.py` (now in Research-AI-mono `PE_FineTuning/src/int8/`, formerly `make_batch_dynamic.py` here) rewrites the proto directly and gives
a truly dynamic INT8 graph (used for the sweep below; not a change to the deployed engine).

## 3. Batch-size sweep (1 → 256 frames per call, H100)

Five engines, one dynamic engine each with profile min 1 / opt 32 / max 256 (`sweep_build.sh`):
`pe_old` (HF `onnx/` lineage, NaN guard), `pe_new` (`new_onnx/`), `ftpe_fp16` (FT_PE 260318
5-D graph run as (1, N)), `int8_deployed` and `int8_oproj` (the two INT8 graphs made
batch-dynamic with `make_batch_dynamic.py`). One engine per process. Frame set: 512 frames =
COCO 200 + PIA CCTV 120 + INT8-bench test clips 96 (16 × 6, the gate tensor) + uniform-random
96; reference = fp32 PyTorch of the same weights (TF32 off). Every frame is encoded in batches
of exactly N (last batch padded), so the parity numbers are per batch size.

**Parity is independent of batch size for every engine: max |Δ| between the batch-N and
batch-1 embeddings is exactly 0.0 (bit-identical) at all 14 sizes.** Versus fp32:

| engine | cos min / mean (512 frames) | MSE | random cos | gate cos_video / mse_video (bench, 16 clips) |
|---|---|---|---|---|
| pe_old | 0.99758 / 0.99992 | 1.6e-07 | 0.99999 | 0.99998 / 4.3e-08 |
| pe_new | 0.99865 / 0.99992 | 1.5e-07 | 0.99999 | 0.99998 / 4.2e-08 |
| ftpe_fp16 | 0.99961 / 0.99997 | 4.9e-08 | 0.99999 | 0.99999 / 1.1e-08 |
| int8_deployed | 0.97783 / 0.99661 | 6.6e-06 | 0.99555 | 0.99805 / 3.8e-06 |
| int8_oproj | 0.98504 / 0.99662 | 6.6e-06 | 0.99550 | 0.99807 / 3.8e-06 |

Throughput, frames/s from the median GPU time per call (min-based in parentheses; the GPU is
shared with another project's `gpu_cpu_load.py --duty 0.5`, which inflates the median of calls
longer than ~100 ms while the min stays on the plateau):

| frames/call | pe_old | pe_new | ftpe_fp16 | int8_deployed | int8_oproj |
|---|---|---|---|---|---|
| 1 | 186 (188) | 351 (357) | 278 (287) | 400 (406) | 381 (389) |
| 2 | 265 (271) | 530 (535) | 449 (451) | 562 (568) | 528 (540) |
| 4 | 327 (329) | 647 (649) | 646 (650) | 730 (743) | 710 (718) |
| 8 | 358 (360) | 761 (781) | 752 (759) | 906 (910) | 871 (876) |
| 12 | 383 (385) | 792 (817) | 817 (832) | 974 (978) | 935 (936) |
| 16 | 386 (389) | 823 (859) | 830 (848) | 1019 (1023) | 977 (981) |
| 24 | 397 (400) | 838 (860) | 856 (882) | 1043 (1050) | 997 (1006) |
| 32 | 525 (538) | 923 (945) | 965 (995) | 1229 (1242) | 1170 (1185) |
| 48 | 401 (408) | 861 (885) | 883 (897) | 1096 (1109) | 1051 (1062) |
| 64 | 367 (412) | 872 (883) | 888 (912) | 1106 (1118) | 1060 (1073) |
| 96 | 358 (413) | 869 (888) | 900 (911) | 1116 (1125) | 1075 (1087) |
| 128 | 314 (412) | 706 (891) | 794 (909) | 1117 (1131) | 1080 (1087) |
| 192 | 296 (411) | 707 (892) | 750 (912) | 1007 (1137) | 990 (1098) |
| 256 | 290 (338) | 710 (891) | 669 (915) | 938 (1139) | 808 (1099) |

Latency per call (median / min, ms): `sweep_results_2026-12-01/summary.md`.

Reading:

* **Saturation is at 24–32 frames per call for every engine.** The N = 32 row is the profile's
  opt shape (TensorRT tunes tactics there), so it is a local peak; the plateau from 48 up is
  pe_old ≈ 410, pe_new ≈ 890, ftpe_fp16 ≈ 910, int8_deployed ≈ 1130, int8_oproj ≈ 1090 fr/s
  (min-based). Nothing is gained past 32 frames per call on this GPU; latency just grows
  linearly (pe_new 34.7 ms at 32, 73.4 ms at 64, 287 ms at 256).
* **Batch 1 is the worst case:** 2.5 ms per frame for INT8, 2.85 ms for pe_new, 5.4 ms for pe_old.
  Any module that encodes one crop per call runs at 30–40 % of its saturated throughput.
* **INT8 vs fp16 FT_PE at the plateau: 1130 vs 910 fr/s = 1.24x**, less than the 1.42x at the
  static BT 12 contract (10.6 ms vs 15.2 ms). The dynamic INT8 engine at N = 12 is 12.3 ms,
  slower than the static-12 engine (10.6 ms) because its tactics were tuned for opt = 32; and
  at N = 32 it reaches 1229 fr/s, 9 % above the static-12 engine's 1128. So the deployment
  contract (static BT 12) costs about 9 % against a static- or opt-32 build, but production's
  FPS2_T6 buffer is 2 clips × 6 frames = 12, so a larger batch would need a service change.
* **`out_proj` INT8 is slower at every batch size** (3–5 %), consistent with section 2.
* **pe_old degrades above 32** (525 → 290 fr/s at 256, and already 401 at 48) because its
  unfused attention materialises the (N, 16, 577, 577) score matrix; pe_new stays flat.

Engines, graphs and raw JSON/logs: `sweep_results_2026-12-01/` (per-engine JSON with every
metric per batch size, per-layer profiles of the two static INT8 engines, build logs).
