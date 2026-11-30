"""Four-way comparison: old PE, new PE (4-D, per-frame, normalized) and old FT_PE, new FT_PE
(5-D video -> per-frame embeddings, unnormalized). Parity through fp32 onnxruntime and fp16
TensorRT on COCO frames and 8-frame CCTV windows, plus per-engine throughput.

    python fourway_eval.py --coco DIR --windows DIR --pe-old-onnx .. --pe-new-onnx .. \
        --ftpe-old-onnx .. --ftpe-new-onnx .. --pe-old-eng .. --pe-new-eng .. --ftpe-old-eng .. --ftpe-new-eng ..
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "perception_models"))
import core.vision_encoder.transforms as transforms  # noqa: E402

T = 8


def l2(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def stats(a, b):
    a, b = l2(a.reshape(-1, a.shape[-1])), l2(b.reshape(-1, b.shape[-1]))
    c = (a * b).sum(-1); mse = ((a - b) ** 2).mean(-1)
    return f"cos min {c.min():.6f} mean {c.mean():.6f} | mse mean {mse.mean():.2e} | max|d| {np.abs(a - b).max():.2e}"


def ort_run(path, feed_name, x, bs):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {feed_name: x[i:i + bs]})[0] for i in range(0, len(x), bs)])


class Engine:
    def __init__(self, path):
        import tensorrt as trt
        logger = trt.Logger(trt.Logger.ERROR)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.eng = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.inp = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.out = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        self.odt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}[self.eng.get_tensor_dtype(self.out)]

    def run(self, x, bs):
        outs = []
        for i in range(0, len(x), bs):
            outs.append(self._one(x[i:i + bs]))
        return np.concatenate(outs)

    def _one(self, xb):
        xt = torch.from_numpy(np.ascontiguousarray(xb)).cuda()
        self.ctx.set_input_shape(self.inp, tuple(xt.shape))
        ot = torch.empty(tuple(self.ctx.get_tensor_shape(self.out)), dtype=self.odt, device="cuda")
        self.ctx.set_tensor_address(self.inp, xt.data_ptr()); self.ctx.set_tensor_address(self.out, ot.data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return ot.float().cpu().numpy()

    def time_ms(self, shape, iters=50):
        xt = torch.randn(*shape, device="cuda")
        self.ctx.set_input_shape(self.inp, tuple(xt.shape))
        ot = torch.empty(tuple(self.ctx.get_tensor_shape(self.out)), dtype=self.odt, device="cuda")
        self.ctx.set_tensor_address(self.inp, xt.data_ptr()); self.ctx.set_tensor_address(self.out, ot.data_ptr())
        s = torch.cuda.current_stream().cuda_stream
        for _ in range(10):
            self.ctx.execute_async_v3(s)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(iters):
            self.ctx.execute_async_v3(s)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3


def main():
    ap = argparse.ArgumentParser()
    for k in ("coco", "windows", "pe-old-onnx", "pe-new-onnx", "ftpe-old-onnx", "ftpe-new-onnx",
              "pe-old-eng", "pe-new-eng", "ftpe-old-eng", "ftpe-new-eng"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n-coco", type=int, default=64)
    a = ap.parse_args()
    pre = transforms.get_image_transform(336)

    coco = sorted(glob.glob(os.path.join(a.coco, "*.jpg")))[:a.n_coco]
    xc = torch.stack([pre(Image.open(f).convert("RGB")) for f in coco]).numpy().astype(np.float32)
    wins = sorted(d for d in glob.glob(os.path.join(a.windows, "*")) if os.path.isdir(d))
    xw = np.stack([torch.stack([pre(Image.open(f).convert("RGB")) for f in sorted(glob.glob(d + "/*.jpg"))[:T]]).numpy()
                   for d in wins]).astype(np.float32)                       # (W, T, 3, H, W)
    print(f"sets: coco {xc.shape}  cctv windows {xw.shape}")
    xc5 = xc[: (len(xc) // T) * T].reshape(-1, T, 3, 336, 336)             # COCO as pseudo-windows for FT_PE
    xw4 = xw.reshape(-1, 3, 336, 336)                                       # CCTV frames for PE

    E = {k: Engine(getattr(a, k.replace("-", "_"))) for k in ("pe-old-eng", "pe-new-eng", "ftpe-old-eng", "ftpe-new-eng")}

    for set_name, x4, x5 in (("COCO", xc, xc5), ("CCTV windows", xw4, xw)):
        print(f"\n== {set_name}: {len(x4)} frames")
        t0 = time.time()
        pe_o, pe_n = ort_run(a.pe_old_onnx, "image", x4, 8), ort_run(a.pe_new_onnx, "image", x4, 8)
        ft_o, ft_n = ort_run(a.ftpe_old_onnx, "video", x5, 1), ort_run(a.ftpe_new_onnx, "video", x5, 1)
        print(f"  [onnxruntime fp32, {time.time() - t0:.0f}s]")
        print(f"   PE   old vs new : {stats(pe_o, pe_n)}  bit-identical {np.array_equal(pe_o, pe_n)}")
        print(f"   FTPE old vs new : {stats(ft_o, ft_n)}  bit-identical {np.array_equal(ft_o, ft_n)}")
        pe_ot, pe_nt = E["pe-old-eng"].run(x4, 16), E["pe-new-eng"].run(x4, 16)
        ft_ot, ft_nt = E["ftpe-old-eng"].run(x5, 2), E["ftpe-new-eng"].run(x5, 2)
        print("  [TensorRT fp16]")
        print(f"   PE   old eng vs new eng : {stats(pe_ot, pe_nt)}")
        print(f"   PE   new eng vs fp32    : {stats(pe_nt, pe_n)}")
        print(f"   FTPE old eng vs new eng : {stats(ft_ot, ft_nt)}")
        print(f"   FTPE new eng vs fp32    : {stats(ft_nt, ft_n)}")
        print(f"   FTPE old eng vs fp32    : {stats(ft_ot, ft_o)}")
        sys.stdout.flush()

    print("\n== throughput (fp16 engines, GPU time per call, frames/s)")
    for frames in (8, 16, 64):
        row = []
        for k, shape in (("pe-old-eng", (frames, 3, 336, 336)), ("pe-new-eng", (frames, 3, 336, 336)),
                         ("ftpe-old-eng", (frames // T, T, 3, 336, 336)), ("ftpe-new-eng", (frames // T, T, 3, 336, 336))):
            ms = E[k].time_ms(shape)
            row.append(f"{k:12s} {ms:7.2f} ms  {frames / ms * 1e3:7.0f} fr/s")
        print(f"  {frames:3d} frames: " + " | ".join(row))


if __name__ == "__main__":
    main()
