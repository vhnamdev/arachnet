"""Compare ArachNet's learning rule with PPO on turning toward an object.

Both train the same brain in the same number of arena runs, with 8 strength changes per
batch of runs. Every brain is then scored on arena scenes that no training run has used.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import torch

from core.connectivity import build_connectivity
from training.arena import TurnArena
from training.policy import evaluate, make_brain, make_encoder
from training.ppo import PPO
from training.trace_rl import TraceRL


COPIES, DECISIONS = 64, 40
CHECKPOINTS = (12, 24, 36, 48)
SCENES, SCENE_SEED = 1000, 999_001


class TimedTraceRL(TraceRL):
    """Control: changes shrink with time alone, whatever the results are."""

    batches = 0

    def _adjust_alertness(self, shift: float) -> None:
        self.batches += 1
        self.alertness = 1 / (1 + self.batches / 8)


METHODS = {
    "arachnet": TraceRL,
    "arachnet_all_regions": lambda brain: TraceRL(brain, judge_regions=False, can_be_bored=False),
    "arachnet_never_bored": lambda brain: TraceRL(brain, can_be_bored=False),
    "arachnet_always_alert": lambda brain: TraceRL(brain, adapt_alertness=False),
    "arachnet_timed": TimedTraceRL,
    "ppo": PPO,
}


def run(job: tuple[str, int]) -> list[dict]:
    method, seed = job
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    brain = make_brain(build_connectivity(), seed)
    encoder = make_encoder(brain)
    arena, learner = TurnArena(COPIES, encoder, seed), METHODS[method](brain)
    rows = []
    for batch in range(1, max(CHECKPOINTS) + 1):
        learner.update(arena, DECISIONS)
        if batch in CHECKPOINTS:
            score = evaluate(brain, TurnArena(SCENES, encoder, SCENE_SEED), DECISIONS)
            rows.append({"method": method, "seed": seed, "training_runs": batch * COPIES,
                         "in_view_at_end": round(score["in_view_at_end"], 4),
                         "reward": round(float(score["reward"]), 3)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30, 40)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, product(args.methods, args.seeds)):
            rows += result
            scores = "  ".join(f"{r['training_runs']}: {r['in_view_at_end']:.1%}" for r in result)
            print(f"{result[0]['method']:<21} seed {result[0]['seed']}  {scores}", flush=True)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
