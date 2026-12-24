#!/bin/bash
# one.sh PY OUT tag method seed ENV...
cd "$(dirname "$0")"; PY=$1 OUT=$2 T=$3 M=$4 s=$5; shift 5; mkdir -p $OUT; f=$OUT/$T.$s
[ -f $f.jsonl ] && exit 0
env OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" $PY draft.py $T $M $s > $f.part 2> $f.err && mv $f.part $f.jsonl
