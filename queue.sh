#!/bin/bash
# queue.sh: draft wiring first on 12 seeds, then tuning of our rule on 6
S=$(cd "$(dirname "$0")/.."; pwd); P=/home/user/venv/bin/python; O=$S/out33
{ for s in 6 7 8 9 10 11 12 13 14 15 16 17; do echo "direct arachnet $s DIRECT=1"; echo "arc10 arachnet $s ARC=0.10"; done
  for s in 6 7 8 9 10 11; do for l in 0.006 0.01 0.0015; do echo "o_lr$l arachnet $s LR=$l"; done; echo "o_c10 arachnet $s LR=0.003 CUR=0.1"; done
} | xargs -P4 -L1 $S/fz18/one.sh $P $O
