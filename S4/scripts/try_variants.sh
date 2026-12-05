#!/bin/sh
cd "$(dirname "$0")/../HazeGen"
PY=../.venv/bin/python
mkdir -p ../out_try
run() {
  if [ -n "$3" ]; then W="--w $3"; else W=""; fi
  $PY run_batch_v2.py --config configs/inference/stage1.yaml --src ../data/VOC/images --dst ../out_try/$1 --list list_try6.txt --fp16 --failed_log ../out_try/failed.txt --prompt "$2" $W > ../out_try/$1.log 2>&1
}
run light "light haze, thin mist, slightly hazy."
run dense "dense fog, thick fog, heavy smog, very low visibility."
run w05 "hazy, foggy, misty, obscure, smoggy." 0.5
echo ALLDONE > ../out_try/DONE
