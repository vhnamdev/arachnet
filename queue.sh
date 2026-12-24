#!/bin/bash
# Five lessons, spider / random / GRU, seeds 6-17. Resumable: finished runs are skipped.
# queue.sh PYTHON OUT WORKERS
cd "$(dirname "$0")"
for s in 6 7 8 9 10 11 12 13 14 15 16 17; do
  echo "n_spider arachnet $s WIRE=spider"; echo "n_random arachnet $s WIRE=random"
  echo "n_gru ppo_gru $s LR=0.006 ENT=0.03"
done | xargs -P"$3" -L1 ./one.sh "$1" "$2"
