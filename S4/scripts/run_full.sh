#!/bin/sh
# Supervisor: safe to start many times (flock). Keeps running run_batch.py until
# every image in the list has a valid output. Triggered by cron every 10 min + @reboot.
H=${H:-$(cd "$(dirname "$0")/.." && pwd)}  # S4 root: HazeGen/, data/, .venv/
PY=$H/.venv/bin/python
exec 9>$H/.lock
/usr/bin/flock -n 9 || exit 0
[ -f $H/DONE ] && exit 0
[ -f $H/STUCK ] && exit 0
cd $H/HazeGen
LIST=image_list_10845.txt
SRC=../data/VOC/images
DST=../out/hazegen_raw
noprog=0
while :; do
  before=$($PY ../scripts/verify.py $LIST $SRC $DST)
  if [ "$before" = "0" ]; then
    left=$($PY ../scripts/verify.py $LIST $SRC $DST --deep 2>>../full.log)
    if [ "$left" = "0" ]; then
      echo "=== FINISHED, all verified $(date)" >> ../full.log
      touch $H/DONE
      crontab -l 2>/dev/null | grep -v hazegen-job | crontab -
      exit 0
    fi
    before=$left
  fi
  echo "=== run start $(date), missing=$before" >> ../full.log
  $PY run_batch.py --config configs/inference/stage1.yaml --src $SRC --dst $DST --list $LIST --fp16 >> ../full.log 2>&1
  after=$($PY ../scripts/verify.py $LIST $SRC $DST)
  echo "=== run end $(date), missing=$after" >> ../full.log
  if [ "$after" -ge "$before" ]; then noprog=$((noprog+1)); else noprog=0; fi
  if [ $noprog -ge 3 ]; then
    echo "=== STUCK: no progress in 3 runs, missing=$after $(date)" >> ../full.log
    touch $H/STUCK
    exit 1
  fi
  sleep 20
done
