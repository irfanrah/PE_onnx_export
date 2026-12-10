<<T_HEAD>>
| Method (TRT, H100) | Call size, engine min/opt/max | Max verified channels (p95 < 500 ms) | Mean ms | Std/tick ms | p95 ms | Max ms | fr/s | Gain |
|---|---|---|---|---|---|---|---|---|
| **Baseline: PE** (zero-shot), old ONNX (NaN-guard attention), fp16 | 1 call, 1/256/512 | 157 ± 0 (157 in all 10 runs) | 496.84 ± 0.05 | 0.03 | 496.89 ± 0.06 | 496.91 ± 0.06 | 316.0 ± 0.0 | 1.00x |
| **PE** (zero-shot), **new ONNX** (fused MHA), fp16 | 1 call, 1/256/512 | 440.1 ± 2.0 (range 437–444) | 489.09 ± 1.37 | 7.24 | 498.77 ± 0.77 | 500.15 ± 1.10 | 899.8 ± 3.5 | 2.80x |
| FT-PE INT8, same engine profile as the PE rows | up to 512, 1/256/512 | 569 ± 0 (569 in all 10 runs) | 498.61 ± 0.27 | 0.82 | 499.66 ± 0.15 | 499.88 ± 0.20 | 1141.2 ± 0.6 | 3.62x |
| **FT-PE INT8 in production today** | 16, 1/12/16 | 509.6 ± 0.5 (range 509–510) | 499.27 ± 0.50 | 0.07 | 499.36 ± 0.51 | 499.40 ± 0.52 | 1020.7 ± 0.3 | 3.25x |
| **FT-PE INT8 proposed 1** (opt 16) | 16, 1/16/16 | 592 ± 0 (592 in all 10 runs) | 496.94 ± 0.01 | 0.07 | 497.04 ± 0.03 | 497.10 ± 0.04 | 1191.3 ± 0.0 | 3.77x |
| **FT-PE INT8 proposed 2** (64 per call) | 64, 1/64/64 | 631.9 ± 0.8 (range 631–633) | 498.29 ± 0.40 | 0.70 | 499.36 ± 0.42 | 499.67 ± 0.45 | 1268.1 ± 2.0 | 4.02x |
