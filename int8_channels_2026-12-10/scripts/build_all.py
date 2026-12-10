"""Strongly-typed INT8 engines from the batch-dynamic graph, one per profile."""
import sys, time, json
sys.path.insert(0, "/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning")
from src.int8 import build_engine
onnx, out = sys.argv[1], sys.argv[2]
for mn, op, mx in [(1,12,16),(1,16,16),(1,32,32),(1,64,64),(1,128,128),(1,256,512),(1,16,64),(1,512,512)]:
    p = f"{out}/int8_p{mn}-{op}-{mx}.engine"
    t = time.time()
    try:
        build_engine.build_engine(onnx, p, min_bt=mn, opt_bt=op, max_bt=mx, mode="strongly_typed", workspace_gib=40)
        print("BUILT", p, f"{time.time()-t:.0f}s", json.dumps(build_engine.inspect_engine(p)), flush=True)
    except Exception as e:
        print("FAILED", p, repr(e), flush=True)
print("BUILD_ALL_DONE")
