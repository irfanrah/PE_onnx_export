"""Frame set (bench 96 = gate tensor, random 96) + fp32 PyTorch reference for mrg_b33f33a33."""
import json, os, sys
import numpy as np, torch
OUT = sys.argv[1]
ROOT = "/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning"
sys.path.insert(0, ROOT + "/bluevlm_trainer/modules/PE/perception_models")
import core.vision_encoder.pe as pe
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
xb = np.load(ROOT + "/output/int8/mrg_b33f33a33/eval_pe_int8_bench_test_f6_96.npy")[:96].astype(np.float32)
rng = np.random.default_rng(0)
xr = ((rng.integers(0, 256, size=(96, 3, 336, 336), dtype=np.uint8).astype(np.float32) / 255.0) - 0.5) / 0.5
x = np.concatenate([xb, xr]).astype(np.float32)
np.save(OUT + "/frames.npy", x); json.dump({"bench": [0, 96], "random": [96, 192]}, open(OUT + "/frames_index.json", "w"))
sd = torch.load(ROOT + "/output/int8/mrg_b33f33a33/deploy_fp32.pt", map_location="cpu", weights_only=True); sd = sd.get("state_dict", sd)
m = pe.CLIP.from_config("PE-Core-L14-336-splitqkv", pretrained=False)
miss, unexp = m.load_state_dict(sd, strict=False); assert not miss and not unexp
m = m.eval().cuda().float(); outs = []
with torch.no_grad():
    for i in range(0, len(x), 16):
        outs.append(m.encode_image(torch.from_numpy(x[i:i+16]).cuda(), normalize=True).float().cpu().numpy())
e = np.concatenate(outs); np.save(OUT + "/ref_mrg.npy", e); print("REFS_DONE", x.shape, e.shape)
