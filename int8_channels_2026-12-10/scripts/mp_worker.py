"""One service process: one engine, one call of `bt` frames per 0.5 s tick, paced from a shared start time."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/work/kur_TrainData/finetune_pe/code/PE_onnx_export")
from batch_sweep import Engine
eng, bt, t_start, phase, ticks, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
E = Engine(eng, "4d"); xt = torch.randn(bt, 3, 336, 336, device="cuda"); E._bind(xt); s = torch.cuda.current_stream().cuda_stream
for _ in range(5): E.ctx.execute_async_v3(s)
torch.cuda.synchronize(); lat = []
late = time.time() > t_start
for k in range(ticks):
    sched = t_start + phase + k * 0.5
    d = sched - time.time()
    if d > 0: time.sleep(d)
    E.ctx.execute_async_v3(s); torch.cuda.synchronize(); lat.append((time.time() - sched) * 1e3)
json.dump(dict(lat=lat, late=late), open(out, "w"))
