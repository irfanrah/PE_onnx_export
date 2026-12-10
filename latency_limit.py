"""Largest batch per call that stays under a latency budget, for one TensorRT engine.

    python latency_limit.py --engine E --layout 4d|5d --budget-ms 500 --frames frames.npy \
        --index frames_index.json --ref ref_pe.npy --out result.json --name pe_new

Latency per call is measured with CUDA events (warm-up 5, then >= 20 s or 40 iterations, at most
200). For every batch size evaluated we keep mean / p95 / max / min / median and throughput
(= batch / mean, frames per second). The largest batch N with stat(N) < budget is found by integer
bisection on the monotone latency curve, once per criterion (p95 = primary, then mean, max, min),
sharing evaluated points. The `min` criterion approximates an idle GPU when another process shares
it (gpu_cpu_load.py: busy 0.5 s of every 1 s), because a call that falls inside the idle half runs
at full speed; p95 / max then include the time-sliced calls.

Parity (cos / MSE vs the fp32 PyTorch reference, video-pooled metric on the bench clips, max |diff|
versus batch 1) is checked at the p95-limit batch and at the engine's max batch.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from batch_sweep import Engine, l2, parity


def time_stats(E, n, min_s=20.0, min_iters=40, max_iters=200):
    xt = torch.randn(*E.shape(n), device="cuda")
    E._bind(xt)
    s = torch.cuda.current_stream().cuda_stream
    for _ in range(5):
        E.ctx.execute_async_v3(s)
    torch.cuda.synchronize()
    times = []
    t0 = time.perf_counter()
    while (time.perf_counter() - t0 < min_s or len(times) < min_iters) and len(times) < max_iters:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); E.ctx.execute_async_v3(s); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    t = np.array(times)
    return {"n": n, "mean_ms": float(t.mean()), "std_ms": float(t.std()), "median_ms": float(np.median(t)),
            "p95_ms": float(np.percentile(t, 95)), "max_ms": float(t.max()), "min_ms": float(t.min()), "iters": int(len(t)),
            "fps_mean": n / float(t.mean()) * 1e3, "fps_min": n / float(t.min()) * 1e3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True); ap.add_argument("--layout", choices=["4d", "5d"], default="4d")
    ap.add_argument("--budget-ms", type=float, default=500.0)
    ap.add_argument("--frames", required=True); ap.add_argument("--index", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--name", default=None)
    ap.add_argument("--repeats", type=int, default=1, help="independent re-measurements of the p95 limit")
    ap.add_argument("--min-s", type=float, default=20.0); ap.add_argument("--min-iters", type=int, default=40)
    a = ap.parse_args()
    E = Engine(a.engine, a.layout)
    name = a.name or os.path.basename(a.engine)
    print(f"{name}: profile {E.min_n}..{E.max_n}, budget {a.budget_ms} ms, device mem {E.eng.device_memory_size_v2/2**30:.2f} GiB", flush=True)
    cache = {}

    def ev(n):
        if n not in cache:
            cache[n] = time_stats(E, n, min_s=a.min_s, min_iters=a.min_iters)
            r = cache[n]
            print(f"  N={n:4d}  mean {r['mean_ms']:8.2f} +- {r['std_ms']:6.2f}  p95 {r['p95_ms']:8.2f}  max {r['max_ms']:8.2f}  "
                  f"min {r['min_ms']:8.2f}  median {r['median_ms']:8.2f}  ({r['iters']} it)  {r['fps_mean']:6.1f} fr/s", flush=True)
        return cache[n]

    def find_max(stat):
        """largest n in [min_n, max_n] with stat(n) < budget (latency monotone in n)."""
        lo, hi = E.min_n, E.max_n
        if ev(hi)[stat] < a.budget_ms:
            return hi, True
        if ev(lo)[stat] >= a.budget_ms:
            return None, False
        # seed from the throughput at the max batch: n ~ budget * fps
        guess = int(a.budget_ms * cache[hi]["fps_" + ("min" if stat == "min_ms" else "mean")] / 1e3)
        guess = min(max(guess, lo + 1), hi - 1)
        if ev(guess)[stat] < a.budget_ms:
            lo = guess
        else:
            hi = guess
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ev(mid)[stat] < a.budget_ms:
                lo = mid
            else:
                hi = mid
        return lo, False

    limits = {}
    for stat in ["p95_ms", "mean_ms", "max_ms", "min_ms"]:
        n, capped = find_max(stat)
        limits[stat] = {"n": n, "capped_by_profile": capped, "stats": cache.get(n)}
        print(f"  limit[{stat} < {a.budget_ms:.0f}] = {n}{' (engine max)' if capped else ''}", flush=True)

    x = np.load(a.frames).astype(np.float32); idx = json.load(open(a.index)); ref = np.load(a.ref)
    base = E.run_all(x, 1)
    par = {}
    for tag, n in [("p95_limit", limits["p95_ms"]["n"]), ("engine_max", E.max_n)]:
        if n is None:
            continue
        out = E.run_all(x, n)
        p = parity(out, ref, idx)
        p["batch_invariance_maxabs_vs_batch1"] = float(np.abs(l2(out) - l2(base)).max())
        par[tag] = {"n": n, **p}
        print(f"  parity @N={n}: cos_all min {p['all']['cos_min']:.5f} mean {p['all']['cos_mean']:.5f}  mse {p['all']['mse_mean']:.2e}  "
              f"gate cos_video {p['bench_video']['cos_video_mean']:.5f} mse_video {p['bench_video']['mse_video_mean']:.2e}  "
              f"random cos {p['random']['cos_mean']:.5f}  max|d| vs batch1 {p['batch_invariance_maxabs_vs_batch1']:.1e}", flush=True)

    # repeats: re-measure the p95 limit from scratch, bisecting in a +-25 % bracket around run 1
    repeats = [{"run": 1, **limits["p95_ms"]["stats"]}] if limits["p95_ms"]["n"] else []
    n1 = limits["p95_ms"]["n"]
    for r in range(2, a.repeats + 1):
        if not n1:
            break
        cache.clear()
        lo, hi = max(E.min_n, int(n1 * 0.75)), min(E.max_n, int(n1 * 1.25) + 1)
        while ev(lo)["p95_ms"] >= a.budget_ms and lo > E.min_n:
            lo = max(E.min_n, lo // 2)
        while ev(hi)["p95_ms"] < a.budget_ms and hi < E.max_n:
            hi = min(E.max_n, hi * 2)
        if ev(hi)["p95_ms"] < a.budget_ms:
            lo = hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ev(mid)["p95_ms"] < a.budget_ms:
                lo = mid
            else:
                hi = mid
        repeats.append({"run": r, **cache[lo]})
        print(f"  repeat {r}: limit[p95 < {a.budget_ms:.0f}] = {lo}", flush=True)
    agg = {}
    if repeats:
        for k in ["n", "mean_ms", "std_ms", "p95_ms", "max_ms", "min_ms", "fps_mean"]:
            v = np.array([x[k] for x in repeats], dtype=float)
            agg[k] = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}
        print(f"  {len(repeats)} runs: N {agg['n']['mean']:.1f} +- {agg['n']['std']:.1f}  mean {agg['mean_ms']['mean']:.2f} +- {agg['mean_ms']['std']:.2f} ms  "
              f"p95 {agg['p95_ms']['mean']:.2f} +- {agg['p95_ms']['std']:.2f}  max {agg['max_ms']['mean']:.2f} +- {agg['max_ms']['std']:.2f}  "
              f"fr/s {agg['fps_mean']['mean']:.1f} +- {agg['fps_mean']['std']:.1f}", flush=True)

    json.dump({"engine": a.engine, "name": name, "budget_ms": a.budget_ms, "profile": [E.min_n, E.max_n],
               "device_memory_gib": E.eng.device_memory_size_v2 / 2**30,
               "points": [cache[k] for k in sorted(cache)], "limits": limits, "parity": par,
               "repeats": repeats, "aggregate": agg},
              open(a.out, "w"), indent=1)
    print("LIMIT_DONE", a.out)


if __name__ == "__main__":
    main()
