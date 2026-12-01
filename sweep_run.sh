#!/bin/bash
# Run batch_sweep.py for the five sweep engines (one process each) and summarize.
# Usage: sweep_run.sh <engines dir> <refs dir (frames.npy, ref_*.npy)> <out dir>
set -u
cd "$(dirname "$0")"
E=$1; R=$2; O=$3; mkdir -p "$O"
PY=/home/work/venvs/ftpe/bin/python
SIZES=1,2,4,8,12,16,24,32,48,64,96,128,192,256
run() {  # name layout ref
  PYTHONWARNINGS=ignore $PY batch_sweep.py --engine "$E/$1.engine" --layout "$2" --frames "$R/frames.npy" \
    --index "$R/frames_index.json" --ref "$R/ref_$3.npy" --sizes $SIZES --out "$O/$1.json" --name "$1" \
    2>&1 | grep -v "Warning\|warnings.warn" | tee "$O/$1.log"
}
run pe_old 4d pe
run pe_new 4d pe
run ftpe_fp16 5d ftpe
run int8_deployed 4d mrg
run int8_oproj 4d mrg
$PY sweep_summary.py "$O" | tee "$O/summary.md"
echo SWEEP_RUN_DONE
