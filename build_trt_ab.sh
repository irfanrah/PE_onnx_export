#!/bin/bash
# Build fp16 dynamic-batch TensorRT engines for the old and new vision ONNX with the same
# profile as run.sh (1/4/16) and record build + timing logs and per-layer info.
#   ./build_trt_ab.sh <old_vision.onnx> <new_vision.onnx> <out_dir>
set -e
OLD=$1; NEW=$2; OUT=${3:-trt_ab}
mkdir -p "$OUT"
for tag in old new; do
  src=$([ $tag = old ] && echo "$OLD" || echo "$NEW")
  trtexec --onnx="$src" --saveEngine="$OUT/vision_$tag.engine" --fp16 \
    --minShapes=image:1x3x336x336 --optShapes=image:4x3x336x336 --maxShapes=image:16x3x336x336 \
    --profilingVerbosity=detailed --exportLayerInfo="$OUT/layers_$tag.json" \
    --warmUp=500 --iterations=200 --avgRuns=50 > "$OUT/build_$tag.log" 2>&1
  echo "$tag build exit $?"
done
echo BUILD_DONE
