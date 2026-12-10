#!/bin/bash
# 10-run p95 limit for the baseline and the proposed profiles (GPU must be idle)
W=${INT8_CH_WORK:?set INT8_CH_WORK to the work folder holding engines/ refs/ res/}; O=/home/work/kur_TrainData/finetune_pe/code/PE_onnx_export/int8_channels_2026-12-10
PY=/home/work/venvs/ftpe/bin/python; export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
for cfg in "p1-12-16 16" "p1-16-16 16" "p1-64-64 64" "p1-12-16 12"; do set -- $cfg
  $PY $O/scripts/limit_repeat.py --engine $W/engines/int8_$1.engine --chunk $2 --name $1_c$2 --out $O/res/limit_$1_c$2.json 2>&1 | grep -v -i warn
done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo LIMIT_ALL_DONE
