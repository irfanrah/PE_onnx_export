# Largest batch under 0.5 s per call: old vs new PE ONNX in TensorRT (H100 80GB, TRT 10.14, fp16)

Question: how many frames (= CCTV channels at one frame per channel per call) can one TensorRT call
of the base PE-Core-L14-336 vision encoder take and still finish in under 0.5 s, old ONNX
(HF `onnx/` lineage, NaN guard in attention) versus new ONNX (`new_onnx/`, fused MHA).

Setup (`limit_build.sh`, `latency_limit.py`):

* one fp16 engine per graph, profile min 1 / opt 256 / max 512 frames; one engine per process
* latency per call by CUDA events, warm-up 5, then >= 20 s or 40 iterations (max 200) per batch size
* the largest batch N with stat(N) < 500 ms is found by integer bisection, once per criterion
  (p95, mean, max, min); throughput = N / mean latency
* parity at the limit batch and at 512 vs the fp32 PyTorch reference on the 512-frame set
  (COCO 200 / CCTV 120 / bench clips 96 / random 96), plus max |diff| vs batch 1

## A. Measured with the GPU shared (`gpu_cpu_load.py --duty 0.5`, busy 0.5 s of every 1 s) — PRELIMINARY

Every call near 0.5 s overlaps the busy half-second, so mean / p95 / max are inflated by up to 2x
and the old engine looks far slower than it is. Limits by the p95 criterion:

| graph | max verified batch (p95 < 500 ms) | mean ms | p95 ms | max ms | min ms | throughput fr/s (N/mean) |
|---|---|---|---|---|---|---|
| old ONNX (NaN guard) | 78 | 338.4 | 495.1 | 515.7 | 247.8 | 230.5 |
| new ONNX (fused MHA) | 215 | 333.6 | 459.5 | 485.5 | 240.0 | 644.4 |

Other criteria under the same load: mean < 500 ms → old 115 / new 324; max < 500 ms → old 75 /
new 210; min < 500 ms (calls that landed in the idle half) → old 152 / new 447.

Idle expectation from the trtexec build-time timing of the same engines at 256 frames (min of the
run: old 478 ms = 535 fr/s, new 259 ms = 990 fr/s): old ≈ 255–265, new ≈ 480–495 frames per call.

## B. Idle GPU (keepalive job stopped 2026-12-01 15:40), 10 independent runs — FINAL

Run 1 = full bisection (all criteria), runs 2–10 = fresh bisection of the p95 limit in a ±25 %
bracket; each batch size timed for >= 10 s / 30 iterations. Values are mean ± std over the 10 runs;
"std/call" is the within-run per-call std at the limit batch; throughput = N / mean.

| graph (fp16 TRT, H100) | max verified batch (p95 < 500 ms) | mean ms | std/call ms | p95 ms | max ms | throughput fr/s |
|---|---|---|---|---|---|---|
| old ONNX (NaN-guard attention) | 157 ± 0 (157 in all 10 runs) | 496.84 ± 0.05 | 0.03 | 496.89 ± 0.06 | 496.91 ± 0.06 | 316.0 ± 0.0 |
| new ONNX (fused MHA) | 440 ± 2 (437–444) | 489.1 ± 1.4 | 7.2 | 498.8 ± 0.8 | 500.2 ± 1.1 | 899.8 ± 3.5 |

Other criteria (run 1): old 157 for mean / max / min as well (per-call jitter 0.03 ms);
new 457 (mean), 443 (max), 458 (min).

**Opt-shape effect (grid timing, `idle/grid_*.json`).** Latency is linear in N except at the
profile's opt shape (256), where TensorRT's tuned tactics apply:

| N | old ms (fr/s) | new ms (fr/s) |
|---|---|---|
| 128 | 405.6 (316) | |
| 157 | 497.0 (316) | |
| 160 | 506.9 (316) | |
| 240 | 758.9 (316) | |
| **256 (opt)** | **480.1 (533)** | **263.9 (970)** |
| 288 | 910.7 (316) | |
| 384 | | 435.3 (882) |
| 448 | | 499.9 (896) |
| 512 | 1016 at 320 | 580.2 (882) |

The old graph's unfused attention gets a 1.7x faster kernel set only at exactly N = 256; every
other batch size runs at 316 fr/s. So with this dynamic engine the old graph's limit is 157, but
a static or opt-tuned engine at N = 256 also fits in 0.5 s (480 ms). The new graph is only 9 %
faster at its opt shape, so its 440 limit is representative; an engine tuned at N ≈ 480 would
likely reach ~480. Conclusion either way: new ONNX takes 2.8x (dynamic, 440 vs 157) or ~1.8x
(opt-tuned, ~480 vs 256) more frames per 0.5 s call than the old ONNX.

## Parity (identical at the limit batch and at 512; max |diff| vs batch 1 = 0.0, bit-identical)

| graph | cos min / mean (512 frames) | MSE | gate cos_video / mse_video (bench clips) | random cos |
|---|---|---|---|---|
| old ONNX | 0.99535 / 0.99991 | 1.71e-07 | 0.99998 / 4.18e-08 | 0.99998 |
| new ONNX | 0.99864 / 0.99992 | 1.56e-07 | 0.99998 / 4.21e-08 | 0.99998 |

Engine memory: old 15.9 GiB device memory at max 512 (unfused attention materialises the
(N, 16, 577, 577) score matrix), new 5.1 GiB.
