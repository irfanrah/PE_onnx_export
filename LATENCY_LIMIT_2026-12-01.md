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

## B. Idle GPU (after the load job ends, 2026-12-01 19:11)

Pending; `limit_results_2026-12-01/idle/` will hold the JSON/logs and this section the table.

## Parity (identical at the limit batch and at 512; max |diff| vs batch 1 = 0.0, bit-identical)

| graph | cos min / mean (512 frames) | MSE | gate cos_video / mse_video (bench clips) | random cos |
|---|---|---|---|---|
| old ONNX | 0.99535 / 0.99991 | 1.71e-07 | 0.99998 / 4.18e-08 | 0.99998 |
| new ONNX | 0.99864 / 0.99992 | 1.56e-07 | 0.99998 / 4.21e-08 | 0.99998 |

Engine memory: old 15.9 GiB device memory at max 512 (unfused attention materialises the
(N, 16, 577, 577) score matrix), new 5.1 GiB.
