#!/bin/sh
cd "$(dirname "$0")/../HazeGen"
PY=../.venv/bin/python
for w in 0.7 1.1 1.4; do
  $PY run_batch_v2.py --config configs/inference/stage1.yaml --src ../data/VOC/images --dst ../out_try/w$w --list list_try6.txt --fp16 --failed_log ../out_try/failed.txt --w $w > ../out_try/w$w.log 2>&1
done
echo ALLDONE > ../out_try/DONE2
