#!/bin/bash
# Draft runs, not part of the project. usage: draft.sh PYTHON OUTPUT_DIR WORKERS "SEEDS" "tag method ENV=..." ...
set -u; cd "$(dirname "$0")"; PY=$1; OUT=$2; N=$3; SEEDS=$4; shift 4; mkdir -p "$OUT"; export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
for v in "$@"; do set -- $v; for s in $SEEDS; do echo "${@:3} $PY draft.py $1 $2 $s"; done; done | xargs -P"$N" -L1 env >> "$OUT/runs.jsonl" 2>>"$OUT/err.txt"
echo finished >> "$OUT/done.txt"
