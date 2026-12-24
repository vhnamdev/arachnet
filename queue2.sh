#!/bin/bash
# queue.sh: spider and whole-brain random wiring under the lesson where speed gives nothing away
S=$(cd "$(dirname "$0")/.."; pwd)
for s in 6 7 8 9 10 11 12 13 14 15 16 17; do echo "l2spider arachnet $s WIRE=spider"; echo "l2random arachnet $s WIRE=random"; done | xargs -P4 -L1 $S/fz19/one.sh /home/user/venv/bin/python $S/out34
