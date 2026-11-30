"""Re-export FT_PE-Core-L14-336_260318 (merged LoRA, split-QKV) with the TRAINER's vendored PE
(Research-AI-mono, stock F.scaled_dot_product_attention, no NaN guard) under the pinned
torch 2.2.0 / onnx 1.18.0 env, in the production 5-D contract:

    video (B, T, 3, 336, 336) fp32  ->  video_embedding (B, T, 1024), NOT normalized   (no_mean_pooling)
    video (B, T, 3, 336, 336) fp32  ->  video_features  (B, 1024),    NOT normalized   (mean-pooled)

This is the same contract as the files on PIA-SPACE-LAB/FT_PE-Core-L14-336_260318 (producer
torch 2.5.1). The export repo's own vendored PE cannot load split-QKV checkpoints, which is why
export_lora.py was never the generator of those files.

    PYTHONPATH= LD_LIBRARY_PATH= <pinned python> export_ftpe_trainer_pe.py --weights deploy_fp32.pt --out DIR
"""
import argparse
import os
import sys
import time

TRAINER_PE = "/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning/bluevlm_trainer/modules/PE/perception_models"
sys.path.insert(0, TRAINER_PE)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import core.vision_encoder.pe as pe  # noqa: E402

print("pe module:", pe.__file__, "| torch", torch.__version__)
assert "bluevlm_trainer" in pe.__file__, "wrong PE vendored copy on sys.path"


class NoMeanPool(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, video):
        b, n, c, h, w = video.size()
        f = self.m.encode_image(video.reshape(b * n, c, h, w), normalize=False)
        return f.reshape(b, n, -1)


class MeanPool(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, video):
        return self.m.encode_video(video, normalize=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="merged plain state_dict (deploy_fp32.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="FT_PE-Core-L14-336_260318")
    ap.add_argument("--frames", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sd = torch.load(a.weights, map_location="cpu")
    sd = sd.get("state_dict", sd)
    split = any(k.endswith(".attn.q_proj.weight") for k in sd)
    cfg = "PE-Core-L14-336" + ("-splitqkv" if split else "")
    model = pe.CLIP.from_config(cfg, pretrained=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"{cfg}: missing {len(missing)} unexpected {len(unexpected)}")
    assert not missing and not unexpected, (missing[:3], unexpected[:3])
    model.eval()

    video = torch.randn(1, a.frames, 3, 336, 336, dtype=torch.float32)
    for wrapper, out_name, suffix, dyn in (
        (NoMeanPool, "video_embedding", "_vision_no_mean_pooling", {0: "batch", 1: "frames"}),
        (MeanPool, "video_features", "_vision", {0: "batch"}),
    ):
        out = os.path.join(a.out, f"{a.name}{suffix}.onnx")
        t0 = time.time()
        # torch 2.2's legacy exporter cannot translate SDPA with a float `scale` kwarg
        # ("z_(): incompatible function arguments"); torch >= 2.5 can, and torch >= 2.9 needs
        # dynamo=False to keep the legacy tracer (same as src/int8/export_onnx.py).
        kw = {"dynamo": False} if tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 9) else {}
        with torch.no_grad():
            torch.onnx.export(
                wrapper(model).eval(), (video,), out,
                export_params=True, input_names=["video"], output_names=[out_name],
                dynamic_axes={"video": {0: "batch", 1: "num_frames"}, out_name: dyn},
                opset_version=17, **kw,
            )
        print(f"-> {out}  ({time.time() - t0:.0f}s)")
    print("FTPE_EXPORT_DONE")


if __name__ == "__main__":
    main()
