#!/bin/bash
# Engines for the 0.5 s latency-limit study: pe_old / pe_new fp16, profile min 1 / opt 256 / max 512.
# Usage: limit_build.sh <outdir>
set -u
cd "$(dirname "$0")"
OUT=$1; mkdir -p "$OUT"
build_fp16() {  # name onnx
  trtexec --onnx="$2" --saveEngine="$OUT/$1.engine" --fp16 --minShapes=image:1x3x336x336 \
    --optShapes=image:256x3x336x336 --maxShapes=image:512x3x336x336 > "$OUT/build_$1.log" 2>&1; echo "$1 exit $?"
}
build_fp16 pe_old ../PE_onnx_export_old/onnx_old/PE-Core-L14-336/PE-Core-L14-336_vision.onnx
build_fp16 pe_new new_onnx/PE-Core-L14-336_vision.onnx
echo LIMIT_BUILD_DONE
