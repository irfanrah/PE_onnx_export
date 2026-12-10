#!/bin/bash
W=${INT8_CH_WORK:?set INT8_CH_WORK to the work folder holding engines/ refs/ res/}; PY=/home/work/venvs/ftpe/bin/python; export PYTHONWARNINGS=ignore
DEP=/home/work/kur_TrainData/finetune_pe/code/Research-AI-mono/PE_FineTuning/output/int8/mrg_b33f33a33/engines/int8_sigma2_5_max_fp16_bt12_p1-12-16.engine
$PY $W/xengine.py $W 2>&1 | grep -v -i warn
$PY $W/tick_sim.py --engine $DEP --chunk 12 --pad --name static12_c12 --out $W/res/tick_static12_c12.json 2>&1 | grep -v -i warn
$PY $W/tick_sim.py --engine $W/engines/int8_p1-12-16.engine --chunk 16 --name p1-12-16_c16 --out $W/res/tick_p1-12-16_c16.json 2>&1 | grep -v -i warn
$PY $W/tick_sim.py --engine $W/engines/int8_p1-12-16.engine --chunk 12 --name p1-12-16_c12 --out $W/res/tick_p1-12-16_c12.json 2>&1 | grep -v -i warn
$PY $W/mp_run.py $W/engines/int8_p1-12-16.engine 16 30,31 $W/res p12-16_bt16_b
$PY $W/mp_run.py $W/engines/int8_p1-16-16.engine 16 16,28,32,36,37 $W/res p16-16_bt16
$PY $W/mp_run.py $W/engines/int8_p1-64-64.engine 64 10 $W/res p64_bt64_b
echo EXTRA_DONE
