# Hunt fixes, development runs

Draft, not part of the brain. `hunt_dev.py` compares four variants on development seeds with scene seed 777001. Run from the repository root:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=. python experiments/drafts/hunt_dev/hunt_dev.py --seeds 7 8 9 --conditions base edge --out hunt_dev3.jsonl
```

Each job takes about 11 minutes on one core. Results are appended after every job, in order.
