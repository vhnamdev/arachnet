"""Compare ArachNet's learning rule with PPO on lessons that build up to hunting.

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
from training.arena import HuntArena, NearFarArena, TurnArena
from training.policy import evaluate, make_brain, make_encoder
from training.ppo import PPO
from training.trace_rl import TraceRL


COPIES = 64
CHECKPOINTS = (12, 24, 36, 48)
SCENES = 1000


class TimedTraceRL(TraceRL):
    """Control: changes shrink with time alone, whatever the results are."""

    batches = 0

    def _adjust_alertness(self, shift: float) -> None:
        self.batches += 1
        self.alertness = 1 / (1 + self.batches / 8)


# In teaching order. A later lesson starts from a brain trained on all earlier ones.
LESSONS = {"turn": TurnArena, "near_far": NearFarArena, "hunt": HuntArena}
METHODS = {
    "arachnet": TraceRL,
    "arachnet_all_regions": lambda brain: TraceRL(brain, judge_regions=False, can_be_bored=False),
    "arachnet_never_bored": lambda brain: TraceRL(brain, can_be_bored=False),
    "arachnet_always_alert": lambda brain: TraceRL(brain, adapt_alertness=False),
    "arachnet_timed": TimedTraceRL,
    "ppo": PPO,
}


def run(job: tuple[str, str, int, int]) -> list[dict]:
    lesson, method, seed, scene_seed = job
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    brain = make_brain(build_connectivity(), seed)
    encoder = make_encoder(brain)
    learner = METHODS[method](brain)
    for earlier in list(LESSONS)[:list(LESSONS).index(lesson)]:
        # The same brain and learner go on from everything they learned before.
        arena = LESSONS[earlier](COPIES, encoder, seed)
        for _ in range(max(CHECKPOINTS)):
            learner.update(arena, arena.decisions)
    arena, rows = LESSONS[lesson](COPIES, encoder, seed), []
    for batch in range(1, max(CHECKPOINTS) + 1):
        learner.update(arena, arena.decisions)
        if batch in CHECKPOINTS:
            score = evaluate(
                brain, LESSONS[lesson](SCENES, encoder, scene_seed), arena.decisions)
            rows.append({"method": method, "seed": seed, "training_runs": batch * COPIES,
                         "success": round(score["success"], 4),
                         "reward": round(float(score["reward"]), 3)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson", choices=LESSONS, default="turn")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30, 40)))
    parser.add_argument("--scene-seed", type=int, default=999_001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, product([args.lesson], args.methods, args.seeds, [args.scene_seed])):
            rows += result
            scores = "  ".join(f"{r['training_runs']}: {r['success']:.1%}" for r in result)
            print(f"{result[0]['method']:<21} seed {result[0]['seed']}  {scores}", flush=True)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
