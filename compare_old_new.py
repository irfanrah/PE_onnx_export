"""Compare the old (NaN-guard) and new vision/text ONNX exports: graph ops, onnxruntime
outputs on a real image/prompts, and, when engine paths are given, TensorRT outputs.

    python compare_old_new.py --old ../PE_onnx_export_old/onnx_old/PE-Core-L14-336 \
                              --new onnx_new/PE-Core-L14-336 \
                              [--engine-old vision_old.engine --engine-new vision_new.engine]

Run under the pinned env for the ORT part; the TensorRT part needs the `tensorrt` python
package (ftpe venv, TRT 10.14) and is skipped if it cannot be imported.
"""
import argparse
import hashlib
import os
import sys
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "perception_models"))
import core.vision_encoder.transforms as transforms  # noqa: E402

CFG = "PE-Core-L14-336"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def graph_summary(p):
    m = onnx.load(p, load_external_data=False)
    c = Counter(n.op_type for n in m.graph.node)
    return len(m.graph.node), c


def cos(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return float((a * b).sum(-1).min())


def ort_run(p, feed):
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    return s.run(None, feed)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--image", default="assets/dog.jpg")
    ap.add_argument("--engine-old")
    ap.add_argument("--engine-new")
    a = ap.parse_args()

    from PIL import Image
    import torch
    pre = transforms.get_image_transform(336)
    tok = transforms.get_text_tokenizer(32)
    img = pre(Image.open(a.image)).unsqueeze(0).numpy().astype(np.float32)
    img4 = np.concatenate([img, img[:, :, :, ::-1], img[:, ::-1], img * 0.5], 0)  # batch 4 variants
    txt = tok(["a diagram", "a dog", "a cat"]).numpy().astype(np.int32)

    print("== graphs")
    feats = {}
    for part in ("vision", "text", "logit_scale"):
        for tag, d in (("old", a.old), ("new", a.new)):
            p = os.path.join(d, f"{CFG}_{part}.onnx")
            n, c = graph_summary(p)
            print(f"  {tag:3s} {part:11s} sha {sha(p)}  size {os.path.getsize(p)/1e6:8.1f} MB  nodes {n:5d}  "
                  f"IsNaN {c['IsNaN']:3d} Where {c['Where']:3d} Cast {c['Cast']:3d} Softmax {c['Softmax']:3d}")
            if part == "vision":
                feats[(tag, "v1")] = ort_run(p, {"image": img})
                feats[(tag, "v4")] = ort_run(p, {"image": np.ascontiguousarray(img4)})
            elif part == "text":
                feats[(tag, "t")] = ort_run(p, {"text": txt})

    print("== onnxruntime fp32 outputs, old vs new")
    for k in ("v1", "v4", "t"):
        o, n = feats[("old", k)], feats[("new", k)]
        print(f"  {k}: shape {o.shape}  max|diff| {np.abs(o - n).max():.3e}  min cos {cos(o, n):.8f}  "
              f"bit-identical {np.array_equal(o, n)}")
    sim_old = (feats[("old", "v1")] @ feats[("old", "t")].T)
    sim_new = (feats[("new", "v1")] @ feats[("new", "t")].T)
    print(f"  image-text sims old {np.round(sim_old, 5).tolist()}  new {np.round(sim_new, 5).tolist()}")

    if not (a.engine_old and a.engine_new):
        return
    try:
        import tensorrt as trt
    except Exception as e:  # noqa: BLE001
        print("TensorRT python not importable here:", e)
        return
    import torch

    def trt_run(path, x):
        logger = trt.Logger(trt.Logger.ERROR)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            eng = rt.deserialize_cuda_engine(f.read())
        ctx = eng.create_execution_context()
        names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
        inp = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        out = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        xt = torch.from_numpy(x).cuda().contiguous()
        ctx.set_input_shape(inp, tuple(xt.shape))
        oshape = tuple(ctx.get_tensor_shape(out))
        odt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}[eng.get_tensor_dtype(out)]
        ot = torch.empty(oshape, dtype=odt, device="cuda")
        ctx.set_tensor_address(inp, xt.data_ptr())
        ctx.set_tensor_address(out, ot.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return ot.float().cpu().numpy()

    print("== TensorRT engines (fp16) vs onnxruntime fp32")
    for bk, x in (("v1", img), ("v4", np.ascontiguousarray(img4))):
        eo, en = trt_run(a.engine_old, x), trt_run(a.engine_new, x)
        ref = feats[("new", bk)]
        print(f"  {bk}: cos(old_trt, ref) {cos(eo, ref):.6f}  cos(new_trt, ref) {cos(en, ref):.6f}  "
              f"cos(old_trt, new_trt) {cos(eo, en):.6f}  max|old-new| {np.abs(eo - en).max():.3e}")


if __name__ == "__main__":
    main()
