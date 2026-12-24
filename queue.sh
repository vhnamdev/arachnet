#!/bin/bash
# Leg sense: queue.sh PYTHON OUT WORKERS. Resumable. All three get the same signal; "off" is the same network with silent legs.
cd "$(dirname "$0")"
for s in 6 7 8 9 10 11 12 13 14 15 16 17; do
  echo "g_spider arachnet $s WIRE=spider"; echo "g_random arachnet $s WIRE=random"
  echo "g_gru ppo_gru $s LR=0.006 ENT=0.03"; echo "g_spider_off arachnet $s WIRE=spider LEGS=off"
done | xargs -P"$3" -L1 ./one.sh "$1" "$2"
