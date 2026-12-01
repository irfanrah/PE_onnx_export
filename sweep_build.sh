#!/bin/bash
# Engines for the batch sweep: one dynamic engine per model, profile min 1 / opt 32 / max 256 frames.
#   pe_old, pe_new : base PE 4-D vision graphs (fp16)
#   ftpe_fp16      : FT_PE 260318 5-D graph, (1,1)/(1,32)/(1,256) frames (fp16)
#   int8_deployed  : deployed mrg_b33f33a33 INT8 graph made batch-dynamic (strongly typed)
#   int8_oproj     : same recipe + out_proj quantized, batch-dynamic (strongly typed)
# Usage: sweep_build.sh <int8_deployed_dyn.onnx> <int8_oproj_dyn.onnx> <outdir>
set -u
cd "$(dirname "$0")"
INT8_DEP=$1; INT8_OPROJ=$2; OUT=$3
mkdir -p "$OUT"
PIPE=/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning
PY=/home/work/venvs/ftpe/bin/python

build_fp16() {  # name onnx input min opt max
  trtexec --onnx="$2" --saveEngine="$OUT/$1.engine" --fp16 --minShapes="$3:$4" --optShapes="$3:$5" --maxShapes="$3:$6" \
    > "$OUT/build_$1.log" 2>&1; echo "$1 exit $?"
}
build_fp16 pe_old ../PE_onnx_export_old/onnx_old/PE-Core-L14-336/PE-Core-L14-336_vision.onnx image 1x3x336x336 32x3x336x336 256x3x336x336
build_fp16 pe_new new_onnx/PE-Core-L14-336_vision.onnx image 1x3x336x336 32x3x336x336 256x3x336x336
build_fp16 ftpe_fp16 ftpe_new/FT_PE-Core-L14-336_260318_vision_no_mean_pooling.onnx video 1x1x3x336x336 1x32x3x336x336 1x256x3x336x336

build_int8() {  # name onnx
  PYTHONWARNINGS=ignore $PY -c "
import sys; sys.path.insert(0, '$PIPE')
from src.int8 import build_engine
build_engine.build_engine('$2', '$OUT/$1.engine', min_bt=1, opt_bt=32, max_bt=256, mode='strongly_typed', workspace_gib=24)
print(build_engine.inspect_engine('$OUT/$1.engine'))
" > "$OUT/build_$1.log" 2>&1; echo "$1 exit $?"
}
build_int8 int8_deployed "$INT8_DEP"
build_int8 int8_oproj "$INT8_OPROJ"
echo SWEEP_BUILD_DONE
