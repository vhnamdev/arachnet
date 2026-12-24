#!/bin/bash
# Five lessons with leg sense, lost-prey practice and a reward for every right decision.
# queue2.sh PYTHON OUT WORKERS. Resumable.
cd "$(dirname "$0")"
for s in 6 7 8 9 10 11 12 13 14 15 16 17; do
  echo "f_spider arachnet $s WIRE=spider"; echo "f_random arachnet $s WIRE=random"
  echo "f_gru ppo_gru $s LR=0.006 ENT=0.03"
done | xargs -P"$3" -L1 ./one.sh "$1" "$2"
