# New PE ONNX and FT-PE INT8: review of the six notes and channel (CH) simulation

2026-12-10 · H100 80 GB · TensorRT 10.14.1 · model `mrg_b33f33a33` INT8

## 1. Result in one table

How many channels one encoder stream carries inside the 0.5 s tick (one frame per channel per tick), from the PE baseline to the new ONNX and to FT-PE INT8. Idle H100, TensorRT 10.14, 10 independent runs per row, values are mean ± std over the runs.

| Method (TRT, H100) | Call size, engine min/opt/max | Max verified channels (p95 < 500 ms) | Mean ms | Std/tick ms | p95 ms | Max ms | fr/s | Gain |
|---|---|---|---|---|---|---|---|---|
| **Baseline: PE** (zero-shot), old ONNX (NaN-guard attention), fp16 | 1 call, 1/256/512 | 157 ± 0 (157 in all 10 runs) | 496.84 ± 0.05 | 0.03 | 496.89 ± 0.06 | 496.91 ± 0.06 | 316.0 ± 0.0 | 1.00x |
| **PE** (zero-shot), **new ONNX** (fused MHA), fp16 | 1 call, 1/256/512 | 440.1 ± 2.0 (range 437–444) | 489.09 ± 1.37 | 7.24 | 498.77 ± 0.77 | 500.15 ± 1.10 | 899.8 ± 3.5 | 2.80x |
| FT-PE INT8, same engine profile as the PE rows | up to 512, 1/256/512 | 569 ± 0 (569 in all 10 runs) | 498.61 ± 0.27 | 0.82 | 499.66 ± 0.15 | 499.88 ± 0.20 | 1141.2 ± 0.6 | 3.62x |
| **FT-PE INT8 in production today** | 16, 1/12/16 | 509.6 ± 0.5 (range 509–510) | 499.27 ± 0.50 | 0.07 | 499.36 ± 0.51 | 499.40 ± 0.52 | 1020.7 ± 0.3 | 3.25x |
| **FT-PE INT8 proposed 1** (opt 16) | 16, 1/16/16 | 592 ± 0 (592 in all 10 runs) | 496.94 ± 0.01 | 0.07 | 497.04 ± 0.03 | 497.10 ± 0.04 | 1191.3 ± 0.0 | 3.77x |
| **FT-PE INT8 proposed 2** (64 per call) | 64, 1/64/64 | 631.9 ± 0.8 (range 631–633) | 498.29 ± 0.40 | 0.70 | 499.36 ± 0.42 | 499.67 ± 0.45 | 1268.1 ± 2.0 | 4.02x |

How to read it:

* **Baseline** is the zero-shot PE-Core-L14-336 vision encoder from the old ONNX, whose attention carries a NaN guard that TensorRT cannot fuse. The Gain column is channels relative to this row; fr/s is throughput.
* **PE, new ONNX** is the same model re-exported without the guard. Outputs are bit-identical in ONNX, and one 0.5 s call takes 2.8x more channels. This is the channel gain of the new ONNX work, and it belongs to zero-shot PE modules only.
* **FT-PE INT8** never had the guard, so the new ONNX changes nothing for it. Row 3 puts it on the same engine profile as the two PE rows for a like-for-like comparison: 569 channels, 3.6x the baseline and 1.3x the new-ONNX PE.
* **FT-PE INT8 in production today** uses the service defaults (`FT_PE_INT8_OPT_BT=12`, `MAX_BT=16`) with full calls of 16 channels. It carries fewer channels than row 3 because a call of 16 is small and is not the batch size the engine was tuned for (opt 12).
* **Proposed 1** rebuilds the engine with opt 16 so that the 16-channel call is the tuned one: 510 → 592 channels, **+16 % over production today**, no other change.
* **Proposed 2** raises the call to 64 channels with opt 64 / max 64: 632 channels, **+24 % over production today**. Larger calls add about 1 % more (section 5.1).
* The three FT-PE INT8 engines in rows 4–6 come from the same ONNX and calibration and give the same embeddings (INT8 gate cos_video 0.99805; cosine 0.99988 or better against the deployed engine, section 5.4).

Method: the frames of all channels are sent in back-to-back calls of the stated size (the last call takes the remainder) and the time from the first submit to the end of the last call is one sample. Each channel count is timed for at least 10 s; the largest count with p95 below 500 ms is found by integer bisection, fresh in every run. "Std/tick" is the within-run std at the limit; throughput = channels / mean. The two PE rows are the 10-run results of the 12-01 latency-limit note (`latency_limit.py`, one call per tick); the FT-PE INT8 rows were measured on 12-10 with the same criterion (`limit_repeat.py`). Encoder only: decode and preprocessing are not included, and the numbers are for the H100, not the A6000. FT-PE and PE are different models; the table compares channel capacity, not accuracy.

Other findings:

* **The notes left this lever unmeasured.** TensorRT runs the INT8 engine 14–18 % faster when the batch of a call equals the engine's opt shape; the six notes saw the effect but never applied it to the production profile (section 3).
* **Cross-checks agree.** A wall-clock-paced simulation gives 509 / 590 / 630 channels for production today / proposed 1 / proposed 2 (section 5.2), and several service processes on one GPU hold 448 / 512 / 576 channels in the same order (section 5.3).
* **The production engine at 12 channels per call** carries 559 ± 0 channels (1119 frames/s), which confirms that today's 16-channel call loses about 10 % to the opt-shape mismatch.
* **Rejected again:** quantizing `out_proj` (5 % slower, from the 12-01 note).
* **Not covered:** the A6000 production GPU, video decode and preprocessing, and event F1 with the rebuilt engines (section 7).

## 2. What the six notes establish

| note | subject | main result |
|---|---|---|
| `new_onnx_README.md` | base PE re-export without the NaN guard | ONNX output bit-identical; fused attention sites 1 → 25; fp16 engine 1.5x faster at batch 1, 2x at batch 16 |
| `NAN_GUARD_AB_2026-11-30.md` | A/B of the guard removal | 4.58 / 9.17 / 40.9 ms → 3.11 / 5.46 / 20.3 ms at batch 1 / 4 / 16 |
| `FOURWAY_2026-11-30.md` | old PE, new PE, old FT_PE, re-exported FT_PE | only old base PE is slow; channel estimate for `pe_product` ~258 → ~611; FT_PE and FT_PE INT8 unchanged |
| `INT8_RETHINK_2026-11-30.md` | why INT8 FT-PE stops at 1.42x over fp16 | 57 % of engine time is not INT8 (attention, RoPE, LayerNorm); ceiling about 1.45x |
| `OUTPROJ_INT8_2026-12-01.md` | quantizing `out_proj`; batch sweep 1–256 | same accuracy, 5 % slower, rejected; throughput peak at 32 frames per call |
| `LATENCY_LIMIT_2026-12-01.md` | largest batch under 0.5 s, base PE only | old ONNX 157 frames, new ONNX 440 frames per call |

## 3. Review: gaps and corrections

| # | finding | where | effect | status in this report |
|---|---|---|---|---|
| 1 | The service contract is described wrongly. The note says the FPS2_T6 buffer is "2 clips x 6 frames = 12". In `ft_pe_int8/service.py` the window is 1 frame, so one call holds **one frame per channel**; "2 x 6" is only the shape of the validation gate. | OUTPROJ §3 | Batch per call equals channels per call. Raising it is a profile and camera-limit setting, not a change of the temporal logic. | corrected, section 4 |
| 2 | The "saturation at 32 frames per call" is the opt shape of the sweep engine, not a property of batch 32. The note mentions this but never separates the two effects. | OUTPROJ §3 | The real lever (opt shape = call size) was not identified. | measured, section 5.1 |
| 3 | The batch sweep ran while another job used the GPU half of the time, and was never repeated idle for the INT8 engines. | OUTPROJ §3 | Medians above about 100 ms per call are inflated. | repeated idle, section 5.1 |
| 4 | The 0.5 s latency-limit study covers base PE only. | LATENCY_LIMIT | No limit for FT-PE INT8. | measured, section 5.2 |
| 5 | "The deployed INT8 engine is within about 2 % of what INT8 can give" and "the one cheap item is `out_proj`" were not updated after 12-01. `out_proj` came out 5 % slower, and the build profile gives 16–24 % more channels. | INT8_RETHINK | The note reads as "nothing left to gain". | superseded by section 6 |
| 6 | The channel table mixes bases: FT_PE rows use the 64-frame rate, the INT8 row (~394) uses the static-12 rate 1127 frames/s. | FOURWAY | 394 assumes every call has exactly 12 channels. With 16 per call on the production profile the same rule gives 357. | recomputed, section 5.2 |
| 7 | The channel estimate ignores the service limit: `_Int8EngineAdapter` raises an error when a call exceeds the profile max (16). More than 16 channels means more processes on the same GPU. | FOURWAY | Multi-process behaviour was never measured. | measured, section 5.3 |
| 8 | The research "deployed" engine `mrg_b33f33a33` is static 12/12/12 (its sidecar says so), while the Product-AI-mono engine built from the HF ONNX is 1/12/16. The static engine only accepts calls of exactly 12. | OUTPROJ side finding | It cannot be dropped into the service as it is. `make_batch_dynamic.py` fixes it: the 1/12/16 engine built from it is bit-identical to the static engine at 12 and equally fast. | confirmed, section 5.4 |
| 9 | All timings are on the H100. Production target is the A6000 (Ampere). | all notes | Ratios should carry over, absolute channel counts will not. | open, section 7 |
| 10 | `new_onnx/` is untracked in the export repo and an upload script exists; the notes do not record whether it was uploaded to Hugging Face. | repo state | Base-PE modules gain nothing until they point at the new files. | open, section 7 |

Smaller points: INT8_RETHINK says INT8 GEMM covers "50 % of the work" while its own table gives 43 %; fused-layer counts differ between notes (211 and 214) because the profiles differ. Neither changes a conclusion.

## 4. How FT-PE INT8 uses the encoder

`FT_PE_INT8_MODE = FPS2_T6`: every channel delivers one frame each 0.5 s. `_detect` stacks one frame per ready channel and calls the engine once, so **frames per call = channels in the call**. The six-frame temporal pooling happens afterwards on stored embeddings and costs no encoder time. The engine profile comes from `FT_PE_INT8_MIN_BT / OPT_BT / MAX_BT` (default 1 / 12 / 16), and a call larger than the max raises an error.

The capacity question is therefore: how many frames can the encoder embed inside one 0.5 s tick, and how does the answer depend on the profile and on the number of channels per call.

## 5. New measurements (2026-12-10)

Setup: H100 80 GB, TensorRT 10.14.1, GPU idle (0 MiB used before the run). Graph: the deployed `mrg_b33f33a33` INT8 ONNX made batch-dynamic with `make_batch_dynamic.py`, built strongly typed with eight profiles. Reference: fp32 PyTorch of the same weights on 192 frames (96 INT8-bench test frames = the gate tensor, 96 uniform-random). Inputs are already preprocessed tensors on the GPU.

### 5.1 The opt shape decides the speed

![FT-PE INT8 throughput by frames per call](figs/fig1_throughput.png)

Calls at the opt shape of their own engine:

| frames per call | engine profile (min/opt/max) | median ms | p95 ms | frames/s | vs 1/12/16 engine at 16 |
|---|---|---|---|---|---|
| 12 | 12/12/12 (deployed research engine) | 10.65 | 10.71 | 1127 | 1.11x |
| 12 | 1/12/16 | 10.68 | 10.72 | 1124 | 1.10x |
| 16 | 1/12/16 | 15.70 | 15.73 | 1019 | 1.00x |
| 16 | 1/16/16 | 13.52 | 13.55 | 1183 | 1.16x |
| 32 | 1/32/32 | 25.79 | 25.93 | 1241 | 1.22x |
| 64 | 1/64/64 | 49.67 | 50.18 | 1288 | 1.26x |
| 128 | 1/128/128 | 98.49 | 100.13 | 1300 | 1.28x |
| 256 | 1/256/512 | 195.52 | 196.87 | 1309 | 1.28x |
| 512 | 1/512/512 | 391.68 | 393.31 | 1307 | 1.28x |

All engines at all batch sizes, frames/s (bold = the engine's opt shape):

| frames per call | 1/12/16 | 1/16/16 | 1/32/32 | 1/64/64 | 1/128/128 | 1/256/512 | 1/512/512 |
|---|---|---|---|---|---|---|---|
| 1 | 404 | 419 | 402 | 358 | 387 | 352 | 342 |
| 2 | 567 | 580 | 566 | 520 | 557 | 525 | 516 |
| 4 | 757 | 755 | 741 | 737 | 747 | 743 | 713 |
| 8 | 937 | 947 | 931 | 869 | 927 | 866 | 900 |
| 12 | **1124** | 980 | 974 | 974 | 972 | 969 | 987 |
| 16 | 1019 | **1183** | 1023 | 998 | 1015 | 998 | 1004 |
| 24 |  |  | 1049 | 1042 | 1045 | 1042 | 1037 |
| 32 |  |  | **1241** | 1074 | 1079 | 1075 | 1072 |
| 48 |  |  |  | 1108 | 1107 | 1108 | 1103 |
| 64 |  |  |  | **1288** | 1120 | 1122 | 1115 |
| 96 |  |  |  |  | 1132 | 1132 | 1131 |
| 128 |  |  |  |  | **1300** | 1142 | 1137 |
| 192 |  |  |  |  |  | 1145 | 1140 |
| 256 |  |  |  |  |  | **1309** | 1144 |
| 384 |  |  |  |  |  | 1148 | 1146 |
| 512 |  |  |  |  |  | 1147 | **1307** |

Reading:

* Away from the opt shape every engine follows the same curve, which flattens at about 1145 frames/s from 96 frames per call.
* At exactly the opt shape TensorRT uses a faster kernel set: +15 % at 12, +18 % at 16, +15 % at 32 and 64, +14 % at 256 and 512 against the off-shape value of the same batch size.
* The production profile (opt 12, max 16) is therefore at its best with 12 channels per call (1124 frames/s) and loses 9 % with 16 (1019 frames/s). An engine with opt 16 turns that call from 15.70 ms into 13.52 ms.
* The tuned rate grows from 1124 (12) to 1288 (64) and then stays at about 1300. Batches above 64 buy 1 % and cost latency (196 ms per call at 256).

### 5.2 Channel simulation: frames of all channels inside the 0.5 s tick

This is the paced cross-check of the table in section 1 (single run per configuration, more profiles). Every 0.5 s the simulation submits one frame per channel, in calls of a fixed number of frames (the last call takes the remainder; the static engine pads). The tick is paced on the wall clock and latency is counted from the scheduled tick time, so a backlog shows as growing latency. The limit is the largest channel count with p95 below the budget, found by bisection (24 ticks per point).

![Channel ceiling of one encoder stream](figs/fig2_channels.png)

| configuration | calls per tick at the limit | channels, p95 < 500 ms | channels, p95 < 350 ms (70 % of the tick) | vs production profile at 16 per call |
|---|---|---|---|---|
| production profile 1/12/16, 16 per call | 32 | 509 | 353 | 1.00x |
| production profile 1/12/16, 12 per call | 47 | 557 | 391 | 1.09x |
| research static-12 engine, 12 per call (padded) | 47 | 564 | 384 | 1.11x |
| profile 1/16/16, 16 per call | 37 | 590 | 411 | 1.16x |
| profile 1/32/32, 32 per call | 20 | 615 | 432 | 1.21x |
| profile 1/64/64, 64 per call | 10 | 630 | 442 | 1.24x |
| profile 1/128/128, 128 per call | 5 | 629 | 446 | 1.24x |
| profile 1/256/512, 256 per call | 3 | 632 | 434 | 1.24x |
| profile 1/256/512, up to 512 per call (off opt) | 2 | 568 | 401 | 1.12x |
| profile 1/512/512, up to 512 per call | 2 | 635 | 402 | 1.25x |

Reading:

* With the production profile the ceiling is 509 channels at 16 per call and 557 at 12 per call.
* Opt 16 / max 16 with 16 per call: 590 channels, **+16 %** over today's profile at 16 per call.
* Opt 64 / max 64 with 64 per call: 630 channels, **+24 %**. Profiles of 128, 256 and 512 give the same 629–635.
* One call of up to 512 frames on an engine tuned at 256 reaches only 568, because the call is off the opt shape. Large dynamic calls are the wrong direction; fixed-size calls at the opt shape are the right one.
* The 70 % column is comparable with the "~394" of the 11-30 note: 353 for the production profile at 16 per call, 384–391 at 12 per call, 442 with opt 64.
* For comparison with the base-PE latency-limit note (frames inside 0.5 s): old base PE 157, new base PE 440, FT-PE INT8 568 in one untuned dynamic call and 630–635 in tuned calls.

### 5.3 Several service processes on one GPU

Because a call cannot exceed the profile max, more than 16 channels today means more service processes. Each simulated process loads its own engine and makes one call per 0.5 s tick at a random phase; the processes share the GPU by default time-slicing (no MPS). 35 ticks per process are scored.

![Several service processes sharing the H100](figs/fig3_multiproc.png)

| deployment | processes | total channels | median ms | p95 ms | max ms | state |
|---|---|---|---|---|---|---|
| 16 channels per process, opt 12 (production profile) | 1 | 16 | 16 | 16 | 16 | ok |
| 16 channels per process, opt 12 (production profile) | 4 | 64 | 18 | 21 | 21 | ok |
| 16 channels per process, opt 12 (production profile) | 8 | 128 | 16 | 22 | 22 | ok |
| 16 channels per process, opt 12 (production profile) | 16 | 256 | 19 | 45 | 45 | ok |
| 16 channels per process, opt 12 (production profile) | 24 | 384 | 48 | 73 | 106 | ok |
| 16 channels per process, opt 12 (production profile) | 28 | 448 | 113 | 145 | 156 | ok |
| 16 channels per process, opt 12 (production profile) | 30 | 480 | 984 | 1445 | 1517 | backlog |
| 16 channels per process, opt 12 (production profile) | 31 | 496 | 1360 | 2109 | 2177 | backlog |
| 16 channels per process, opt 12 (production profile) | 32 | 512 | 1779 | 2790 | 2902 | backlog |
| 16 channels per process, opt 12 (production profile) | 36 | 576 | 3350 | 5509 | 5670 | backlog |
| 16 channels per process, opt 16 | 16 | 256 | 25 | 46 | 46 | ok |
| 16 channels per process, opt 16 | 28 | 448 | 79 | 115 | 124 | ok |
| 16 channels per process, opt 16 | 32 | 512 | 73 | 123 | 124 | ok |
| 16 channels per process, opt 16 | 36 | 576 | 1326 | 2029 | 2117 | backlog |
| 16 channels per process, opt 16 | 37 | 592 | 1649 | 2593 | 2699 | backlog |
| 64 channels per process, opt 64 | 1 | 64 | 49 | 49 | 49 | ok |
| 64 channels per process, opt 64 | 2 | 128 | 49 | 50 | 53 | ok |
| 64 channels per process, opt 64 | 4 | 256 | 49 | 50 | 50 | ok |
| 64 channels per process, opt 64 | 6 | 384 | 135 | 159 | 161 | ok |
| 64 channels per process, opt 64 | 7 | 448 | 49 | 50 | 50 | ok |
| 64 channels per process, opt 64 | 8 | 512 | 145 | 184 | 185 | ok |
| 64 channels per process, opt 64 | 9 | 576 | 194 | 253 | 254 | ok |
| 64 channels per process, opt 64 | 10 | 640 | 1677 | 2593 | 2669 | backlog |
| 256 channels per process, opt 256 | 1 | 256 | 191 | 192 | 192 | ok |
| 256 channels per process, opt 256 | 2 | 512 | 289 | 289 | 290 | ok |

Reading:

* 16-channel processes with the production profile hold 448 channels (28 processes, p95 145 ms) and fall into a growing backlog at 480.
* The same processes with an opt-16 engine hold 512 channels (32 processes, p95 123 ms) and fail at 576: **+14 %**, the same ratio as the single-call speedup.
* 64-channel processes with an opt-64 engine hold 576 channels (9 processes, p95 253 ms) and fail at 640: **+29 %** over the production profile.
* Latency of an individual call depends on whether its tick collides with another process, which is why the 64-channel curve is not monotonic (random phases). The failure point is set by total throughput, not by the number of processes: time-slicing itself cost little up to 36 processes on this 12-core host.

### 5.4 Embeddings are unchanged

| engine profile | gate cos_video / mse_video vs fp32 | per-frame cos min vs fp32 (192 frames) | cos min / max abs diff vs deployed static-12 engine | activation memory GiB |
|---|---|---|---|---|
| 1/12/16 | 0.99805 / 3.81e-06 | 0.99504 | 1.000000 / 0.0e+00 | 0.15 |
| 1/16/16 | 0.99805 / 3.81e-06 | 0.99505 | 0.999981 / 1.1e-03 | 0.15 |
| 1/32/32 | 0.99805 / 3.81e-06 | 0.99505 | 0.999981 / 1.1e-03 | 0.30 |
| 1/64/64 | 0.99805 / 3.81e-06 | 0.99505 | 0.999883 / 1.4e-03 | 0.60 |
| 1/128/128 | 0.99805 / 3.81e-06 | 0.99505 | 0.999883 / 1.4e-03 | 1.20 |
| 1/256/512 | 0.99805 / 3.81e-06 | 0.99505 | 0.999883 / 1.4e-03 | 4.79 |
| 1/512/512 | 0.99805 / 3.81e-06 | 0.99505 | 0.999883 / 1.4e-03 | 4.51 |
| 12/12/12 (deployed research engine) | 0.99805 / 3.81e-06 | 0.99504 | reference | |

* The gate metric (cos_video on the 16 bench clips, threshold 0.9977) is identical for all profiles.
* The 1/12/16 engine built from the batch-dynamic graph is bit-identical to the deployed static-12 engine. The other profiles differ from it by at most 1.4e-03 in any embedding element (cosine 0.99988 or better), which is kernel ordering, far below the INT8 error itself (cosine 0.998 against fp32).
* Activation memory grows with the profile max: 0.15 GiB at 16, 0.60 GiB at 64, 1.2 GiB at 128. The comment in `ft_pe_int8/config.py` that max 128 needs about 2.1 GB and endangers 16 GB cards is higher than what this graph needs on TensorRT 10.14.

## 6. What can be done for CH on FT-PE INT8

| # | change | effort | measured effect (H100) | risk |
|---|---|---|---|---|
| 1 | Build the engine with **opt = the number of channels a process really sends per call**. For 16-channel processes: `FT_PE_INT8_OPT_BT=16`, max 16. | env variable and engine rebuild, no code | 16-channel call 15.70 → 13.52 ms; ceiling 510 → 592 channels (+16 %); multi-process 448 → 512 | A process that sends 12 per call gets slower with opt 16 (10.68 → 12.25 ms). Match opt to the real count. |
| 2 | Raise channels per process to 64: `FT_PE_INT8_OPT_BT=64`, `FT_PE_INT8_MAX_BT=64`, camera limit 64, and send full calls of 64. | env variables, engine rebuild, camera limit; 0.60 GiB activation memory | ceiling 632 channels (+24 %); multi-process 576 (+29 %); 50 ms per call | Latency per call rises from 14 to 50 ms, still 10 % of the tick. A partly filled call runs at the off-shape rate, so the gain needs full calls or padding to 64. |
| 3 | Fix the research pipeline's static engine with `make_batch_dynamic.py` so that it builds a true 1/opt/max profile. | replace the vendored `_make_axis0_dynamic` step | none on speed (bit-identical at 12); makes items 1 and 2 possible for research checkpoints | none found |
| — | Batches above 64 per call | | +1 % | not worth the latency |
| — | `out_proj` in INT8 | | 5 % slower (12-01 note) | rejected |

Items 1 and 2 use the same ONNX and the same calibration; only the TensorRT build and the batching change. They do not need a new accuracy gate, but an event-F1 spot check with the rebuilt engine is cheap and is still owed (section 7).

## 7. Not measured

* **A6000.** The production engines are built per GPU. The opt-shape effect is a TensorRT tactic choice and should exist on Ampere, but its size has to be measured there.
* **End to end.** Decode, ROI crop, resize, the top-K prompt vote and the event manager are outside these numbers. They are the reason the 70 % column exists; real channel counts will be lower than the encoder ceiling.
* **Event F1 with the rebuilt engines.** Expected to be unchanged (cosine 0.99988 or better against the deployed engine), not yet run.
* **Partly filled calls in production.** How many channels a process really sends per call decides which opt shape is right. This needs the production channel layout.
* **CUDA MPS** for the multi-process case, and more than one execution context per process.
* **Fewer tokens.** At 308 x 308 input the sequence is 485 tokens, below the 512-token limit of TensorRT's INT8 fused attention, and 16 % shorter. This could be a larger step than anything above, but it changes the model input and needs a full accuracy and F1 evaluation. It is an idea only; nothing was measured.
* **Whether `new_onnx/` is on Hugging Face** and which base-PE modules already point at it.

## 8. Files

All under `finetune_pe/code/PE_onnx_export/int8_channels_2026-12-10/`:

* `scripts/` — `build_all.py` (eight profiles), `ch_measure.py` (latency and parity), `limit_repeat.py` + `run_limit.sh` (10-run limit, section 1), `make_headline.py`, `tick_sim.py` (paced channel simulation), `mp_run.py` + `mp_worker.py` (multi-process), `xengine.py` (agreement with the deployed engine), `make_refs.py`, `make_figs.py`, `make_report.py`, `run_all.sh`, `run_extra.sh`
* `res/` — one JSON per engine and per simulation, `limit_*.json`, `run_limit.log`, `run_all.log`, `run_extra.log`, `tables.md`, `headline.md`
* `figs/` — the three figures

Engines (350 MB each) and the batch-dynamic ONNX were built in a temporary folder and are not kept; `build_all.py` rebuilds them in about six minutes. The first pass of two tick simulations (static-12 at 12 per call and production profile at 16 per call) was disturbed and gave non-monotonic latencies; both were repeated and the repeats are the values reported (first pass kept in `run_all.log`).
