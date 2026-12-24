"""Compare ArachNet's learning rule with PPO on lessons that build up to hunting.

Both train the same brain in the same number of arena runs, with 8 strength changes per
batch of runs. `training_runs` counts the lesson itself, without earlier lessons and reviews. Every brain is then scored on arena scenes that no training run has used.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import torch

from core.connectivity import build_connectivity
from interfaces.motor import COMMANDS
from training.arena import HuntArena, NearFarArena, TurnArena
from training.gru import PPOGRU
from training.policy import evaluate, make_brain, make_encoder
from training.ppo import PPO
from training.trace_rl import TraceRL


COPIES = 64
CHECKPOINTS = 4
SCENES = 1000


class TimedTraceRL(TraceRL):
    """Control: changes shrink with time alone, whatever the results are."""

    batches = 0

    def _adjust_alertness(self, shift: float) -> None:
        self.batches += 1
        self.alertness = 1 / (1 + self.batches / 8)


class EProp(TraceRL):
    """Control: reward-based e-prop with random feedback (Bellec et al. 2020).

    Every neuron hears about the chosen command through fixed random weights. There is no
    blame, no boredom and no change of alertness.
    """

    def __init__(self, brain):
        super().__init__(brain, judge_neurons=False, can_be_bored=False,
                         adapt_alertness=False, settles=False)
        self.feedback = torch.randn(len(COMMANDS), 2, brain.half_size) / len(COMMANDS) ** 0.5

    def message(self, chosen, slope, matrix):
        return torch.einsum("bc,csn->bsn", chosen, self.feedback)


class Untrained:
    """Control: the brain as it was drawn at random."""

    def __init__(self, brain):
        pass

    def update(self, arena, decisions: int) -> float:
        return 0.0


# In teaching order. A later lesson starts from a brain trained on all earlier ones.
LESSONS = {"turn": TurnArena, "near_far": NearFarArena, "hunt": HuntArena}
TEACHING = ("mixed", "one_by_one")
# The controls keep the number, sign and starting strength of every input and only redraw where
# it comes from: inside the same region, or anywhere in the brain.
WIRING = ("spider", "random_inside", "random")
METHODS = {
    "arachnet": TraceRL,
    "arachnet_never_settles": lambda brain: TraceRL(brain, settles=False),
    "arachnet_not_judged": lambda brain: TraceRL(brain, judge_neurons=False),
    "arachnet_never_bored": lambda brain: TraceRL(brain, can_be_bored=False),
    "arachnet_always_alert": lambda brain: TraceRL(brain, adapt_alertness=False),
    "arachnet_timed": TimedTraceRL,
    "eprop": EProp,
    "ppo": PPO,
    "ppo_gru": PPOGRU,
    "untrained": Untrained,
}


def teach(learner, arenas: list, batches: int, teaching: str):
    """Train on the last arena and yield after each batch.

    With "mixed" teaching, every new batch is followed by one batch of an earlier lesson in turn,
    because a brain that only practices the newest lesson forgets the others.
    """
    *earlier, newest = arenas
    for batch in range(batches):
        learner.update(newest, newest.decisions)
        if teaching == "mixed" and earlier:
            old = earlier[batch % len(earlier)]
            learner.update(old, old.decisions)
        yield batch + 1


def run(job: tuple[str, str, str, int, int, str, int, int]) -> list[dict]:
    lesson, wiring, method, seed, scene_seed, teaching, earlier_batches, batches = job
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    connectivity = build_connectivity()
    if wiring != "spider":
        connectivity = connectivity.shuffled(seed, within_regions=wiring == "random_inside")
    brain = make_brain(connectivity, seed)
    encoder = make_encoder(brain)
    learner = METHODS[method](brain)
    names = list(LESSONS)[:list(LESSONS).index(lesson) + 1]
    arenas = [LESSONS[name](COPIES, encoder, seed) for name in names]
    # The same brain and learner go through all earlier lessons first.
    for count in range(1, len(names)):
        for _ in teach(learner, arenas[:count], earlier_batches, teaching):
            pass
    rows = []
    for batch in teach(learner, arenas, batches, teaching):
        if batch % (batches // CHECKPOINTS) == 0:
            for name in names:
                scenes = LESSONS[name](SCENES, encoder, scene_seed)
                score = evaluate(brain, scenes, scenes.decisions, getattr(learner, "act", None))
                rows.append({"wiring": wiring, "method": method, "teaching": teaching, "seed": seed,
                             "training_runs": batch * COPIES, "scored_on": name,
                             "success": round(score["success"], 4),
                             "reward": round(float(score["reward"]), 3)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson", choices=LESSONS, default="turn")
    parser.add_argument("--wiring", nargs="+", choices=WIRING, default=["spider"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(50, 60)))
    parser.add_argument("--scene-seed", type=int, default=999_001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--teaching", nargs="+", choices=TEACHING, default=["mixed"])
    parser.add_argument("--earlier-batches", type=int, default=48,
                        help="batches on each earlier lesson before the next one starts")
    parser.add_argument("--batches", type=int, default=48, help="a multiple of 4")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.batches < CHECKPOINTS or args.batches % CHECKPOINTS:
        parser.error("--batches must be a multiple of 4")
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = product(
            [args.lesson], args.wiring, args.methods, args.seeds, [args.scene_seed], args.teaching,
            [args.earlier_batches], [args.batches])
        for result in pool.map(run, jobs):
            rows += result
            scores = "  ".join(
                f"{r['training_runs']} {r['scored_on']}: {r['success']:.1%}" for r in result)
            first = result[0]
            print(f"{first['wiring']:<13} {first['method']:<21} {first['teaching']} "
                  f"seed {first['seed']}  {scores}", flush=True)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
