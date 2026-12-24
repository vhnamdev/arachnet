#!/bin/bash
# Draft, not part of the project: which piece of the learning rule limits the hunt?
# usage: run.sh PYTHON OUTPUT_DIR   (3 processes; run it from an extracted copy of this branch)
set -u; HERE=$(cd "$(dirname "$0")" && pwd); PY=$1; OUT=$2; mkdir -p "$OUT"; ln -sfn "$(cd "$HERE/../../.." && pwd)" "$HERE/fz6"
export SILENT=.3 CLOSE=1 SAT=.5 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
printf '%s\n' 1 4 6 | xargs -P3 -I{} env PRE=1 "$PY" "$HERE/hunt_ablation.py" "$HERE" {} turn,three pre 2>>"$OUT/err.txt"
for v in "same X=1" "noblame NOBLAME=1" "babble BABBLE=.04" "lr3 LRX=.33" "lam LAM=.97"; do set -- $v
  for s in 1 4 6; do echo "$2 $PY $HERE/hunt_ablation.py $HERE $s turn,three $1"; done
done | xargs -P3 -L1 env >> "$OUT/hunt11.jsonl" 2>>"$OUT/err.txt"
echo finished >> "$OUT/done.txt"
