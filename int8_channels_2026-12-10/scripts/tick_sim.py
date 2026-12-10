"""Channel simulation for ft_pe_int8 FPS2_T6: every 0.5 s tick each channel delivers ONE frame
(WINDOW_SIZE = 1), the encoder must embed all N frames before the next tick.  N frames are sent
in chunks of `chunk` frames per TensorRT call (the engine's max batch); the tick is paced on the
wall clock and latency is measured from the scheduled tick time to the end of the last call
(so a backlog shows up as growing latency).  Largest N with p95 latency < budget by bisection."""
import argparse, json, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/work/kur_TrainData/finetune_pe/code/PE_onnx_export")
from batch_sweep import Engine

ap = argparse.ArgumentParser(); ap.add_argument("--engine"); ap.add_argument("--chunk", type=int); ap.add_argument("--name"); ap.add_argument("--out")
ap.add_argument("--tick", type=float, default=0.5); ap.add_argument("--budgets", default="500,350"); ap.add_argument("--ticks", type=int, default=24)
ap.add_argument("--pad", action="store_true", help="static engine: pad the last chunk to the full chunk")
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
    i = 0
    while i < N:
        n = min(c, N - i); call(c if a.pad else n); i += n
    torch.cuda.synchronize()

def run(N):
    for _ in range(3): tick(N)
    lat = []; t0 = time.perf_counter() + 0.05
    for k in range(a.ticks):
        sched = t0 + k * a.tick
        d = sched - time.perf_counter()
        if d > 0: time.sleep(d)
        tick(N); lat.append((time.perf_counter() - sched) * 1e3)
    t = np.array(lat)
    r = dict(n=N, mean_ms=float(t.mean()), p95_ms=float(np.percentile(t, 95)), max_ms=float(t.max()), min_ms=float(t.min()), calls=-(-N // c))
    print(f"  {a.name} N={N:5d} ({r['calls']} calls)  mean {r['mean_ms']:7.1f}  p95 {r['p95_ms']:7.1f}  max {r['max_ms']:7.1f} ms", flush=True)
    return r

cache = {}
def ev(N):
    if N not in cache: cache[N] = run(N)
    return cache[N]
# rough rate for the bracket
tick(c); t = time.perf_counter(); [tick(c) for _ in range(5)]; rate = 5 * c / (time.perf_counter() - t)
res = {}
for b in [float(v) for v in a.budgets.split(",")]:
    lo, hi = 1, int(rate * b / 1e3 * 1.3) + c
    while ev(hi)["p95_ms"] < b: lo, hi = hi, hi * 2
    g = max(lo + 1, min(hi - 1, int(rate * b / 1e3 * 0.97)))
    if ev(g)["p95_ms"] < b: lo = g
    else: hi = g
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ev(mid)["p95_ms"] < b: lo = mid
        else: hi = mid
    res[str(int(b))] = cache.get(lo, dict(n=lo))
    print(f"{a.name} chunk {c}: max channels with p95 < {b:.0f} ms = {lo}", flush=True)
json.dump(dict(name=a.name, engine=a.engine, chunk=c, tick_s=a.tick, rough_fps=rate, limits=res, points=[cache[k] for k in sorted(cache)]), open(a.out, "w"), indent=1)
