"""Per-call latency + parity for one engine at a list of batch sizes (idle GPU, one engine per process)."""
import argparse, json, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/work/kur_TrainData/finetune_pe/code/PE_onnx_export")
from batch_sweep import Engine, l2, parity

def stats(E, n, min_s=4.0, min_it=40, max_it=400):
    xt = torch.randn(*E.shape(n), device="cuda"); E._bind(xt)
    s = torch.cuda.current_stream().cuda_stream
    for _ in range(10): E.ctx.execute_async_v3(s)
    torch.cuda.synchronize(); ts = []; t0 = time.perf_counter()
    while (time.perf_counter() - t0 < min_s or len(ts) < min_it) and len(ts) < max_it:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); E.ctx.execute_async_v3(s); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    t = np.array(ts)
    return dict(n=n, mean_ms=float(t.mean()), std_ms=float(t.std()), median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)),
                min_ms=float(t.min()), max_ms=float(t.max()), iters=len(ts), fps=n / float(np.median(t)) * 1e3)

ap = argparse.ArgumentParser(); ap.add_argument("--engine"); ap.add_argument("--sizes"); ap.add_argument("--refs"); ap.add_argument("--out"); ap.add_argument("--name")
a = ap.parse_args()
E = Engine(a.engine, "4d")
x = np.load(a.refs + "/frames.npy"); idx = json.load(open(a.refs + "/frames_index.json")); ref = np.load(a.refs + "/ref_mrg.npy")
sizes = [int(s) for s in a.sizes.split(",") if E.min_n <= int(s) <= E.max_n]
prof = E.eng.get_tensor_profile_shape(E.inp, 0); rows = []
for n in sizes:
    out = E.run_all(x, n); p = parity(out, ref, idx); r = stats(E, n)
    r.update(cos_min=p["all"]["cos_min"], cos_mean=p["all"]["cos_mean"], gate_cos_video=p["bench_video"]["cos_video_mean"],
             gate_mse_video=p["bench_video"]["mse_video_mean"], random_cos=p["random"]["cos_mean"])
    rows.append(r)
    print(f"{a.name} N={n:4d} median {r['median_ms']:8.2f} p95 {r['p95_ms']:8.2f} min {r['min_ms']:8.2f} ms  {r['fps']:7.0f} fr/s  gate {r['gate_cos_video']:.5f} cosmin {r['cos_min']:.5f}", flush=True)
json.dump(dict(name=a.name, engine=a.engine, profile=[int(prof[0][0]), int(prof[1][0]), int(prof[2][0])],
               device_memory_gib=E.eng.device_memory_size_v2 / 2**30, rows=rows), open(a.out, "w"), indent=1)
