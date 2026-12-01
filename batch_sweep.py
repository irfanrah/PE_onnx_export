"""Batch-size sweep for one TensorRT engine: throughput and parity at every batch size.

One engine per process (two TRT engines in one process slow each other down; see
Research-AI-mono src/int8/validate.time_engine_isolated).

    python batch_sweep.py --engine E --layout 4d|5d --frames frames.npy --index frames_index.json \
        --ref ref_X.npy --sizes 1,2,4,8,12,16,24,32,48,64,96,128,192,256 --out result.json

Per batch size N:
  * parity: every frame of the set is encoded in batches of exactly N (last batch padded by
    repetition), compared with the fp32 PyTorch reference per subset (coco / cctv / bench /
    random): cos min & mean, MSE on L2-normalized embeddings; plus the INT8 gate metric on the
    bench subset (16 clips x 6 frames: normalize -> mean over T -> normalize: cos_video, mse_video)
    and batch invariance (max |diff| vs the smallest batch size run).
  * speed: GPU time per call via CUDA events, warm-up 10, then >= 3 s or 300 iterations;
    median / min / p90 and frames per second. Both median and min are kept because another
    process (gpu_cpu_load.py, 50 % duty) shares the GPU; min approximates the unloaded value.
"""
import argparse
import json
import os
import time

import numpy as np
import torch


def l2(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


class Engine:
    def __init__(self, path, layout):
        import tensorrt as trt
        self.trt = trt
        logger = trt.Logger(trt.Logger.ERROR)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.eng = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.inp = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.out = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        self.odt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}[self.eng.get_tensor_dtype(self.out)]
        prof = self.eng.get_tensor_profile_shape(self.inp, 0)
        self.layout = layout
        ax = 1 if layout == "5d" else 0
        self.min_n, self.max_n = int(prof[0][ax]), int(prof[2][ax])
        self.static = list(prof[0]) == list(prof[2])

    def shape(self, n):
        return (1, n, 3, 336, 336) if self.layout == "5d" else (n, 3, 336, 336)

    def _bind(self, xt):
        self.ctx.set_input_shape(self.inp, tuple(xt.shape))
        ot = torch.empty(tuple(self.ctx.get_tensor_shape(self.out)), dtype=self.odt, device="cuda")
        self.ctx.set_tensor_address(self.inp, xt.data_ptr()); self.ctx.set_tensor_address(self.out, ot.data_ptr())
        return ot

    def run_all(self, x, n):
        """Encode all frames in batches of exactly n (pad the last one by repetition)."""
        outs = []
        for i in range(0, len(x), n):
            xb = x[i:i + n]
            k = len(xb)
            if k < n:
                xb = np.concatenate([xb, np.repeat(xb[-1:], n - k, axis=0)])
            xt = torch.from_numpy(np.ascontiguousarray(xb)).cuda().reshape(self.shape(n))
            ot = self._bind(xt)
            assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            outs.append(ot.float().cpu().numpy().reshape(n, -1)[:k])
        return np.concatenate(outs)

    def time_ms(self, n, min_s=3.0, max_iters=300, min_iters=30):
        xt = torch.randn(*self.shape(n), device="cuda")
        self._bind(xt)
        s = torch.cuda.current_stream().cuda_stream
        for _ in range(10):
            self.ctx.execute_async_v3(s)
        torch.cuda.synchronize()
        times = []
        t0 = time.perf_counter()
        while (time.perf_counter() - t0 < min_s or len(times) < min_iters) and len(times) < max_iters:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); self.ctx.execute_async_v3(s); b.record(); torch.cuda.synchronize()
            times.append(a.elapsed_time(b))
        t = np.array(times)
        return {"median_ms": float(np.median(t)), "min_ms": float(t.min()), "p90_ms": float(np.percentile(t, 90)),
                "iters": int(len(t))}


def parity(out, ref, idx):
    o, r = l2(out), l2(ref)
    res = {}
    for k, (a, b) in idx.items():
        c = (o[a:b] * r[a:b]).sum(-1); mse = ((o[a:b] - r[a:b]) ** 2).mean(-1)
        res[k] = {"cos_min": float(c.min()), "cos_mean": float(c.mean()), "mse_mean": float(mse.mean())}
    # INT8 gate metric on the bench subset (16 clips x 6 frames)
    a, b = idx["bench"]
    ov, rv = l2(o[a:b].reshape(-1, 6, o.shape[-1]).mean(1)), l2(r[a:b].reshape(-1, 6, r.shape[-1]).mean(1))
    res["bench_video"] = {"cos_video_mean": float((ov * rv).sum(-1).mean()), "mse_video_mean": float(((ov - rv) ** 2).mean())}
    res["all"] = {"cos_min": float((o * r).sum(-1).min()), "cos_mean": float((o * r).sum(-1).mean()),
                  "mse_mean": float(((o - r) ** 2).mean(-1).mean())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True); ap.add_argument("--layout", choices=["4d", "5d"], default="4d")
    ap.add_argument("--frames", required=True); ap.add_argument("--index", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--sizes", default="1,2,4,8,12,16,24,32,48,64,96,128,192,256")
    ap.add_argument("--out", required=True); ap.add_argument("--name", default=None)
    a = ap.parse_args()
    x = np.load(a.frames).astype(np.float32); idx = json.load(open(a.index)); ref = np.load(a.ref)
    E = Engine(a.engine, a.layout)
    sizes = [int(s) for s in a.sizes.split(",")]
    sizes = [n for n in sizes if E.min_n <= n <= E.max_n] if not E.static else [E.min_n]
    name = a.name or os.path.basename(a.engine)
    print(f"{name}: profile {E.min_n}..{E.max_n} ({'static' if E.static else 'dynamic'}), sizes {sizes}, frames {x.shape}")
    rows = []; base = None; best = 0.0
    for n in sizes:
        out = E.run_all(x, n)
        p = parity(out, ref, idx)
        if base is None:
            base = out
        inv = float(np.abs(l2(out) - l2(base)).max())
        t = E.time_ms(n)
        fps_med, fps_min = n / t["median_ms"] * 1e3, n / t["min_ms"] * 1e3
        gain = fps_med / best - 1 if best else None
        best = max(best, fps_med)
        row = {"n": n, **t, "fps_median": fps_med, "fps_min": fps_min, "gain_vs_best_before": gain,
               "batch_invariance_maxabs": inv, "parity": p}
        rows.append(row)
        print(f"  N={n:4d}  {t['median_ms']:8.2f} ms (min {t['min_ms']:7.2f})  {fps_med:7.0f} fr/s (min-based {fps_min:7.0f})"
              f"  cos_all min {p['all']['cos_min']:.5f} mean {p['all']['cos_mean']:.5f}  mse {p['all']['mse_mean']:.2e}"
              f"  gate cos_video {p['bench_video']['cos_video_mean']:.5f}  random cos {p['random']['cos_mean']:.5f}"
              f"  inv {inv:.1e}", flush=True)
    json.dump({"engine": a.engine, "name": name, "layout": a.layout, "profile": [E.min_n, E.max_n],
               "rows": rows}, open(a.out, "w"), indent=1)
    print("SWEEP_DONE", a.out)


if __name__ == "__main__":
    main()
