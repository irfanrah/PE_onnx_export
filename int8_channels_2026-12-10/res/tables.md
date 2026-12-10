<<T_OPT>>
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

<<T_OFF>>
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

<<T_TICK>>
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

<<T_MP>>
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

<<T_PAR>>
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
