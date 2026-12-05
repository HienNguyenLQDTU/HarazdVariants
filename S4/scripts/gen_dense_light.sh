#!/bin/sh
# Generate dense (w=0.7) then light (w=1.4) haze for the full VOC list. Resumable.
H=${H:-$(cd "$(dirname "$0")/.." && pwd)}  # S4 root: HazeGen/, data/, .venv/
cd $H/HazeGen
PY=$H/.venv/bin/python
gen() {
  for i in 1 2 3; do
    $PY run_batch_v2.py --config configs/inference/stage1.yaml --src ../data/VOC/images --dst ../$1 --list image_list_10845.txt --fp16 --failed_log ../$1.failed.txt --w $2 >> ../$1.log 2>&1
    n=$(find ../$1 -name '*.png' 2>/dev/null | wc -l)
    echo "=== $1 pass $i: $n/10845 $(date)" >> ../gen2.log
    [ "$n" -ge 10845 ] && break
  done
}
gen dense_VOC_haze 0.7
gen ligth_VOC_haze 1.4
echo ALLDONE $(date) >> ../gen2.log
