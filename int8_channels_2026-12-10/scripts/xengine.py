"""Embeddings of every candidate engine vs the deployed static-12 engine (192 frames)."""
import glob, json, sys, numpy as np
sys.path.insert(0, "/home/work/kur_TrainData/finetune_pe/code/PE_onnx_export")
from batch_sweep import Engine, l2
W = sys.argv[1]; x = np.load(W + "/refs/frames.npy")
DEP = "/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning/output/int8/mrg_b33f33a33/engines/int8_sigma2_5_max_fp16_bt12_p1-12-16.engine"
base = l2(Engine(DEP, "4d").run_all(x, 12)); res = {}
for p in sorted(glob.glob(W + "/engines/*.engine")):
    E = Engine(p, "4d"); prof = E.eng.get_tensor_profile_shape(E.inp, 0); n = int(prof[1][0])
    o = l2(E.run_all(x, n)); c = (o * base).sum(-1)
    res[p.split("int8_")[-1][:-7]] = dict(n=n, cos_min=float(c.min()), cos_mean=float(c.mean()), maxabs=float(np.abs(o - base).max()), mem_gib=E.eng.device_memory_size_v2 / 2**30)
    print(p.split("/")[-1], res[p.split("int8_")[-1][:-7]], flush=True); del E
json.dump(res, open(W + "/res/xengine.json", "w"), indent=1)
