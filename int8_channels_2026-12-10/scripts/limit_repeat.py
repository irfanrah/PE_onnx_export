"""FT-PE INT8 counterpart of latency_limit.py: largest number of frames (= channels, one frame per
channel per 0.5 s tick) that one encoder stream embeds in under `budget` ms, when the frames are
sent in calls of `chunk` frames (last call takes the remainder).  Calls run back to back; one
"tick" is timed from the first submit to the synchronize after the last call.  Per N: warm-up 3,
then >= min_s seconds and >= min_iters ticks.  The p95 limit is found by integer bisection, in
`repeats` independent runs (fresh measurements each run), and reported as mean +- std over runs."""
import argparse, json, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/work/kur_TrainData/finetune_pe/code/PE_onnx_export")
from batch_sweep import Engine

ap = argparse.ArgumentParser(); ap.add_argument("--engine"); ap.add_argument("--chunk", type=int); ap.add_argument("--name"); ap.add_argument("--out")
ap.add_argument("--budget", type=float, default=500.0); ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--min-s", type=float, default=10.0); ap.add_argument("--min-iters", type=int, default=20)
a = ap.parse_args()
E = Engine(a.engine, "4d"); c = a.chunk; s = torch.cuda.current_stream().cuda_stream
xin = torch.randn(c, 3, 336, 336, device="cuda"); outs = {}; cur = [None]

def call(n):
    if cur[0] != n:
        E.ctx.set_input_shape(E.inp, (n, 3, 336, 336))
        if n not in outs: outs[n] = torch.empty(tuple(E.ctx.get_tensor_shape(E.out)), dtype=E.odt, device="cuda")
        E.ctx.set_tensor_address(E.inp, xin.data_ptr()); E.ctx.set_tensor_address(E.out, outs[n].data_ptr()); cur[0] = n
    E.ctx.execute_async_v3(s)

def tick(N):
    t = time.perf_counter(); i = 0
    while i < N:
        n = min(c, N - i); call(n); i += n
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3

def stats(N):
    for _ in range(3): tick(N)
    ts = []; t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.min_s or len(ts) < a.min_iters: ts.append(tick(N))
    t = np.array(ts)
    return dict(n=N, mean_ms=float(t.mean()), std_ms=float(t.std()), p95_ms=float(np.percentile(t, 95)), max_ms=float(t.max()),
                min_ms=float(t.min()), iters=len(ts), fps_mean=N / float(t.mean()) * 1e3)

def limit(lo, hi):
    cache = {}
    def ev(N):
        if N not in cache: cache[N] = stats(N)
        return cache[N]
    while ev(lo)["p95_ms"] >= a.budget: lo = int(lo * 0.9)
    while ev(hi)["p95_ms"] < a.budget: hi = int(hi * 1.1) + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ev(mid)["p95_ms"] < a.budget: lo = mid
        else: hi = mid
    return cache[lo]

for _ in range(20): tick(c)
rate = c / np.median([tick(c) for _ in range(20)]) * 1e3; g = int(rate * a.budget / 1e3)
runs = []
for r in range(1, a.repeats + 1):
    ctr = runs[0]["n"] if runs else g
    res = limit(int(ctr * 0.97), int(ctr * 1.03) + 1); runs.append(dict(run=r, **res))
    print(f"{a.name} run {r}: N={res['n']}  mean {res['mean_ms']:.2f} +- {res['std_ms']:.2f}  p95 {res['p95_ms']:.2f}  max {res['max_ms']:.2f}  {res['fps_mean']:.1f} fr/s ({res['iters']} ticks)", flush=True)
agg = {}
for k in ["n", "mean_ms", "std_ms", "p95_ms", "max_ms", "min_ms", "fps_mean"]:
    v = np.array([x[k] for x in runs], float); agg[k] = dict(mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()))
json.dump(dict(name=a.name, engine=a.engine, chunk=c, budget_ms=a.budget, rate_at_chunk=rate, runs=runs, aggregate=agg), open(a.out, "w"), indent=1)
print("LIMIT_DONE", a.name, agg["n"], flush=True)
