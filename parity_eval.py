"""Old vs new vision export, measured on sets of images: fp32 onnxruntime for both ONNX files
and both fp16 TensorRT engines. Reports cosine and MSE per image set.

    python parity_eval.py --sets coco=DIR cctv=DIR random=N \
        --old-onnx ... --new-onnx ... --old-engine ... --new-engine ... [--limit 200] [--bs 8]

`random=N` generates N synthetic images: uniform noise, gaussian noise, flat colours, checkerboards.
Preprocessing is the repo's own PE transform (resize 336, mean/std 0.5).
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

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_set(spec, limit, pre, rng):
    name, src = spec.split("=", 1)
    if name == "random":
        n = int(src)
        imgs = []
        for i in range(n):
            kind = i % 4
            if kind == 0:
                arr = rng.integers(0, 256, (336, 336, 3), dtype=np.uint8)
            elif kind == 1:
                arr = np.clip(rng.normal(128, 40, (336, 336, 3)), 0, 255).astype(np.uint8)
            elif kind == 2:
                arr = np.full((336, 336, 3), rng.integers(0, 256, 3), dtype=np.uint8)
            else:
                k = int(rng.integers(4, 48))
                yy, xx = np.mgrid[0:336, 0:336]
                arr = (((yy // k + xx // k) % 2) * 255).astype(np.uint8)[..., None].repeat(3, -1)
            imgs.append(Image.fromarray(arr))
    else:
        files = sorted(f for f in glob.glob(os.path.join(src, "**", "*"), recursive=True)
                       if f.lower().endswith(IMG_EXT))
        if limit and len(files) > limit:
            idx = np.linspace(0, len(files) - 1, limit).astype(int)
            files = [files[i] for i in idx]
        imgs = [Image.open(f).convert("RGB") for f in files]
    x = torch.stack([pre(im) for im in imgs]).numpy().astype(np.float32)
    return name, x


def run_ort(path, x, bs):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    return np.concatenate([s.run(None, {name: x[i:i + bs]})[0] for i in range(0, len(x), bs)])


class Engine:
    def __init__(self, path):
        import tensorrt as trt
        self.trt = trt
        logger = trt.Logger(trt.Logger.ERROR)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.eng = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.inp = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.out = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        self.odt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}[
            self.eng.get_tensor_dtype(self.out)]

    def __call__(self, x, bs):
        outs = []
        for i in range(0, len(x), bs):
            xt = torch.from_numpy(x[i:i + bs]).cuda().contiguous()
            self.ctx.set_input_shape(self.inp, tuple(xt.shape))
            ot = torch.empty(tuple(self.ctx.get_tensor_shape(self.out)), dtype=self.odt, device="cuda")
            self.ctx.set_tensor_address(self.inp, xt.data_ptr())
            self.ctx.set_tensor_address(self.out, ot.data_ptr())
            assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            outs.append(ot.float().cpu().numpy())
        return np.concatenate(outs)


def stats(a, b):
    an = a / np.linalg.norm(a, axis=-1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=-1, keepdims=True)
    c = (an * bn).sum(-1)
    mse = ((a - b) ** 2).mean(-1)
    return f"cos min {c.min():.6f} mean {c.mean():.6f} | mse mean {mse.mean():.2e} max {mse.max():.2e} | max|d| {np.abs(a - b).max():.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--old-onnx", required=True)
    ap.add_argument("--new-onnx", required=True)
    ap.add_argument("--old-engine", required=True)
    ap.add_argument("--new-engine", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pre = transforms.get_image_transform(336)
    e_old, e_new = Engine(a.old_engine), Engine(a.new_engine)
    for spec in a.sets:
        name, x = load_set(spec, a.limit, pre, rng)
        t0 = time.time()
        o_onnx = run_ort(a.old_onnx, x, a.bs)
        n_onnx = run_ort(a.new_onnx, x, a.bs)
        o_trt, n_trt = e_old(x, a.bs), e_new(x, a.bs)
        print(f"\n== {name}: {len(x)} images  ({time.time() - t0:.0f}s)")
        print(f"  old_onnx vs new_onnx : {stats(o_onnx, n_onnx)}  bit-identical {np.array_equal(o_onnx, n_onnx)}")
        print(f"  old_trt  vs new_trt  : {stats(o_trt, n_trt)}")
        print(f"  old_trt  vs new_onnx : {stats(o_trt, n_onnx)}")
        print(f"  new_trt  vs new_onnx : {stats(n_trt, n_onnx)}")
        print(f"  NaN/Inf in outputs   : onnx {np.isnan(n_onnx).any() or np.isinf(n_onnx).any()}  "
              f"trt {np.isnan(n_trt).any() or np.isinf(n_trt).any()}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
