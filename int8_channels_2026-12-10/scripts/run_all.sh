#!/bin/bash
W=${INT8_CH_WORK:?set INT8_CH_WORK to the work folder holding engines/ refs/ res/}; PY=/home/work/venvs/ftpe/bin/python; export PYTHONWARNINGS=ignore
DEP=/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning/output/int8/mrg_b33f33a33/engines/int8_sigma2_5_max_fp16_bt12_p1-12-16.engine
SZ=1,2,4,8,12,16,24,32,48,64,96,128,192,256,384,512
echo "== PHASE 1 latency/parity"
$PY $W/ch_measure.py --engine $DEP --sizes 12 --refs $W/refs --out $W/res/lat_static12.json --name static12 2>&1 | grep -v -i warn
for p in 1-12-16 1-16-16 1-16-64 1-32-32 1-64-64 1-128-128 1-256-512 1-512-512; do
  $PY $W/ch_measure.py --engine $W/engines/int8_p$p.engine --sizes $SZ --refs $W/refs --out $W/res/lat_p$p.json --name p$p 2>&1 | grep -v -i warn
done
echo "== PHASE 2 tick simulation"
$PY $W/tick_sim.py --engine $DEP --chunk 12 --pad --name static12_c12 --out $W/res/tick_static12_c12.json 2>&1 | grep -v -i warn
for cfg in "1-12-16 16" "1-16-16 16" "1-32-32 32" "1-64-64 64" "1-128-128 128" "1-256-512 256" "1-256-512 512" "1-512-512 512"; do
  set -- $cfg
  $PY $W/tick_sim.py --engine $W/engines/int8_p$1.engine --chunk $2 --name p$1_c$2 --out $W/res/tick_p$1_c$2.json 2>&1 | grep -v -i warn
done
echo "== PHASE 3 multi-process"
$PY $W/mp_run.py $W/engines/int8_p1-12-16.engine 16 1,4,8,16,24,28,32,36 $W/res p12-16_bt16
$PY $W/mp_run.py $W/engines/int8_p1-64-64.engine 64 1,2,4,6,7,8,9 $W/res p64_bt64
$PY $W/mp_run.py $W/engines/int8_p1-256-512.engine 256 1,2 $W/res p256_bt256
echo ALL_DONE
