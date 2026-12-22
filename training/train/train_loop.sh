#!/usr/bin/env bash
# Overnight: run train_depth.py (env from caller), resuming from depth_last.pt after a crash, up to 6 restarts.
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
for i in 1 2 3 4 5 6; do
  $PY train/train_depth.py >> train_depth.log 2> train_depth.err && { echo "finished" >> train_loop.log; exit 0; }
  echo "$(date +%H:%M) crash (try $i), restarting from depth_last.pt: $(tail -n 1 train_depth.err)" >> train_loop.log
  export RESUME=depth_last.pt; unset EVENT; sleep 60
done
