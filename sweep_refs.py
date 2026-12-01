"""Build the batch-sweep frame set and exact fp32 references (PyTorch, TF32 off, GPU).

Frame set (float32, mean/std 0.5 normalized, (N, 3, 336, 336)):
    coco   240 frames  (20 x 12)        natural images
    cctv   120 frames  (15 windows x 8) PIA CCTV
    bench   96 frames  (16 clips x 6)   INT8 bench test split = the pipeline's gate tensor
    random  96 frames                   uniform uint8 -> same normalization (gate's harsh case)

References (one per weight set, per-frame embeddings, fp32):
    pe       base PE-Core-L14-336 (Meta .pt, export repo's vendored PE), normalized
    ftpe     FT_PE 260318 merged weights (trainer PE), normalized
    mrg      mrg_b33f33a33 merged weights (trainer PE, the deployed INT8 checkpoint), normalized

    python sweep_refs.py --coco DIR --windows DIR --bench eval.npy --out DIR
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER_PE = "/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning/bluevlm_trainer/modules/PE/perception_models"
OUT_ROOT = "/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning/output/int8"


def load_frames(a):
    sys.path.insert(0, os.path.join(HERE, "perception_models"))
    import core.vision_encoder.transforms as transforms
    pre = transforms.get_image_transform(336)
    coco = sorted(glob.glob(os.path.join(a.coco, "*.jpg")))[:240]
    xc = torch.stack([pre(Image.open(f).convert("RGB")) for f in coco]).numpy()
    wins = sorted(d for d in glob.glob(os.path.join(a.windows, "*")) if os.path.isdir(d))[:15]
    xw = np.concatenate([torch.stack([pre(Image.open(f).convert("RGB"))
                                      for f in sorted(glob.glob(d + "/*.jpg"))[:8]]).numpy() for d in wins])
    xb = np.load(a.bench)[:96]
    rng = np.random.default_rng(0)
    xr = ((rng.integers(0, 256, size=(96, 3, 336, 336), dtype=np.uint8).astype(np.float32) / 255.0) - 0.5) / 0.5
    sets = {"coco": xc, "cctv": xw, "bench": xb, "random": xr}
    x = np.concatenate([sets[k] for k in ("coco", "cctv", "bench", "random")]).astype(np.float32)
    idx = {}
    o = 0
    for k in ("coco", "cctv", "bench", "random"):
        idx[k] = [o, o + len(sets[k])]; o += len(sets[k])
    return x, idx


@torch.no_grad()
def embed(model, x, bs=16):
    outs = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs]).cuda()
        outs.append(model.encode_image(xb, normalize=True).float().cpu().numpy())
    return np.concatenate(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True); ap.add_argument("--windows", required=True)
    ap.add_argument("--bench", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x, idx = load_frames(a)
    np.save(os.path.join(a.out, "frames.npy"), x)
    import json
    json.dump(idx, open(os.path.join(a.out, "frames_index.json"), "w"))
    print("frames", x.shape, idx)

    # trainer PE for FT weights (split-QKV checkpoints). `core` was already imported from the
    # export repo for the transforms, so purge it before switching vendored copies.
    def purge():
        for k in [k for k in sys.modules if k == "core" or k.startswith("core.")]:
            del sys.modules[k]
    purge()
    sys.path.insert(0, TRAINER_PE)
    import core.vision_encoder.pe as pe
    assert "bluevlm_trainer" in pe.__file__, pe.__file__
    for tag, ckpt in (("ftpe", os.path.join(OUT_ROOT, "baseline_260318", "deploy_fp32.pt")),
                      ("mrg", os.path.join(OUT_ROOT, "mrg_b33f33a33", "deploy_fp32.pt"))):
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd)
        m = pe.CLIP.from_config("PE-Core-L14-336-splitqkv", pretrained=False)
        miss, unexp = m.load_state_dict(sd, strict=False)
        assert not miss and not unexp, (miss[:3], unexp[:3])
        m = m.eval().cuda().float()
        e = embed(m, x)
        np.save(os.path.join(a.out, f"ref_{tag}.npy"), e)
        print(tag, e.shape, "norm", float(np.linalg.norm(e, axis=1).mean()))
        del m; torch.cuda.empty_cache()

    # base PE through the export repo's vendored PE (fused QKV) with Meta weights
    purge()
    sys.path.remove(TRAINER_PE)
    sys.path.insert(0, os.path.join(HERE, "perception_models"))
    import core.vision_encoder.pe as pe2
    assert "PE_onnx_export/perception_models" in pe2.__file__, pe2.__file__
    m = pe2.CLIP.from_config("PE-Core-L14-336", pretrained=True,
                             checkpoint_path=os.path.join(HERE, "weights", "PE-Core-L14-336.pt"))
    m = m.eval().cuda().float()
    e = embed(m, x)
    np.save(os.path.join(a.out, "ref_pe.npy"), e)
    print("pe", e.shape, "norm", float(np.linalg.norm(e, axis=1).mean()))
    print("REFS_DONE")


if __name__ == "__main__":
    main()
