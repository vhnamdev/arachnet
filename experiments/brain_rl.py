"""Compare ArachNet's learning rule with baselines on lessons that build up to hunting.

All methods train in the same number of arena runs, with 8 strength changes per batch of
runs. `training_runs` counts the lesson itself, without earlier lessons and reviews. Every
network is then scored on arena scenes that no training run has used, both as it is
(`copy` = learning) and as a slow average of its last batches (`copy` = steady).
"""

import os
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from itertools import product
from pathlib import Path

import numpy as np
import torch

from core.connectivity import build_connectivity
from interfaces.motor import COMMANDS
from training.arena import (
    AvoidArena, AvoidPracticeArena, DistanceArena, HuntArena, HuntPracticeArena, LostPreyArena,
    LostPreyPracticeArena, TurnArena)
from training.gru import PPOGRU, gru_act
from training.policy import BRAIN_STEPS, brain_act, evaluate, make_brain, make_encoder
from training.ppo import PPO
from training.steady import SteadyCopy
from training.trace_rl import TraceRL


COPIES = int(os.environ.get("COPIES", 64))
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

    def message(self, chosen, slopes, rates, matrix):
        """Return the same parts as `TraceRL.message`, but without any message between neurons.

        Each neuron hears its feedback while the command is read out, and only its own fading
        potential connects that to its earlier inputs, which is the eligibility trace.
        """
        leak = self.brain.neurons.step_fraction
        heard = torch.einsum("bc,csn->bsn", chosen, self.feedback) / BRAIN_STEPS
        carried, influence, pushes, sources = 0.0, 0.0, [], []
        steps = list(zip(slopes, rates[:-1], rates[1:]))[-self.message_steps:]
        for back, (slope, before, after) in enumerate(reversed(steps)):
            if back < BRAIN_STEPS:
                carried = carried + heard * slope
                influence = influence + heard * after
            push = leak * carried
            carried = carried - push
            pushes.append(push)
            sources.append(torch.cat((before, before.flip(1)), -1))
        self.leftover = carried, torch.zeros_like(carried)
        return torch.stack(pushes), torch.stack(sources), influence


class KeptCopy:
    """The best steady copy so far: a new one replaces it only when it is clearly better.

    "Better" is decided on validation scenes of their own, never on those used for scoring.
    The mean of all lessons has to rise by `RISE` and no lesson may lose more than `LOSS`.
    """

    EVERY, SCENES, SEED = 8, 500, 313_131
    RISE, LOSS = 0.02, 0.05

    def __init__(self):
        self.network, self.marks, self.batch = None, None, 0

    def compare(self, brain, encoder, steady, names, act, batch) -> None:
        marks = {}
        for name in names:
            scenes = LESSONS[name](self.SCENES, encoder, self.SEED)
            marks[name] = evaluate(brain, scenes, scenes.decisions, act(steady))["success"]
        if self.marks is None or (
                np.mean(list(marks.values())) >= np.mean(list(self.marks.values())) + self.RISE
                and all(marks[n] >= self.marks[n] - self.LOSS for n in names)):
            self.network, self.marks, self.batch = copy.deepcopy(steady), marks, batch


class Untrained:
    """Control: the brain as it was drawn at random."""

    def __init__(self, brain):
        pass

    def update(self, arena, decisions: int) -> float:
        return 0.0


# In teaching order. A later lesson starts from a brain trained on all earlier ones.
LESSONS = {"turn": TurnArena, "distance": DistanceArena, "avoid": AvoidArena,
           "lost_prey": LostPreyArena, "hunt": HuntArena}
# Training scenes that differ from the ones used for scoring.
PRACTICE = {"hunt": HuntPracticeArena, "lost_prey": LostPreyPracticeArena,
            "avoid": AvoidPracticeArena}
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


def step_share(batch: int, batches: int) -> float:
    """Draft FADE: how much of the step size is left, from all of it down to a tenth.

    Smaller steps toward the end of the last lesson let a found solution settle.
    """
    return 1 - 0.9 * batch / batches if os.environ.get("FADE") == "on" else 1.0


def teach(learner, arenas: list, batches: int, teaching: str):
    """Train on the last arena and yield after each batch.

    With "mixed" teaching, every new batch is followed by one batch of an earlier lesson in turn,
    because a brain that only practices the newest lesson forgets the others.
    """
    *earlier, newest = arenas
    weak_first = os.environ.get("WEAK") == "on" and teaching == "mixed" and earlier
    if weak_first and not hasattr(learner, "marks"):
        learner.marks, learner.drawing = {}, np.random.default_rng(newest.practice_seed)
    # Once every lesson has been introduced, the newest one has no fixed place either.
    everything = len(arenas) == len(LESSONS)

    def weakest():
        # Practice what goes badly more often; what is mastered keeps a small share.
        pool = arenas if everything else earlier
        need = np.array([max(0.1, 1 - learner.marks.get(type(a), 0.0)) for a in pool])
        return pool[learner.drawing.choice(len(pool), p=need / need.sum())]

    def practice(arena):
        learner.update(arena, arena.decisions)
        if weak_first:
            mark = float(np.mean(arena.succeeding))
            learner.marks[type(arena)] = 0.8 * learner.marks.get(type(arena), mark) + 0.2 * mark

    # TraceRL sets its step from `lr` before each change; PPO keeps it in the optimizer.
    group = learner.optimizer.param_groups[0] if hasattr(learner, "optimizer") else {"lr": 0}
    full = getattr(learner, "lr", group["lr"])
    for batch in range(batches):
        if everything:
            learner.lr = group["lr"] = full * step_share(batch, batches)
        practice(weakest() if weak_first and everything else newest)
        if teaching == "mixed" and earlier:
            practice(weakest() if weak_first else earlier[batch % len(earlier)])
        yield batch + 1


def run(job: tuple[str, str, str, int, int, str, int, int]) -> list[dict]:
    lesson, wiring, method, seed, scene_seed, teaching, earlier_batches, batches = job
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    connectivity = build_connectivity(int(os.environ.get("SIZE", 512)))
    if wiring != "spider":
        connectivity = connectivity.shuffled(seed, within_regions=wiring == "random_inside")
    brain = make_brain(connectivity, seed)
    encoder = make_encoder(brain)
    learner = METHODS[method](brain)
    names = list(LESSONS)[:list(LESSONS).index(lesson) + 1]
    arenas = [PRACTICE.get(name, LESSONS[name])(COPIES, encoder, seed) for name in names]
    for arena in arenas:
        arena.practice_seed = seed
    # The same brain and learner go through all earlier lessons first.
    for count in range(1, len(names)):
        for _ in teach(learner, arenas[:count], earlier_batches, teaching):
            pass
    # Every method also gets a slow average of what it learned, and both are scored.
    network, acting = (learner.policy, gru_act) if method == "ppo_gru" else (brain, brain_act)
    steady = SteadyCopy(network)
    rows, kept = [], KeptCopy()
    keeps = os.environ.get("KEEP") == "on"
    for batch in teach(learner, arenas, batches, teaching):
        steady.follow()
        if keeps and batch % KeptCopy.EVERY == 0:
            kept.compare(brain, encoder, steady.network, names, acting, batch)
        if batch % (batches // CHECKPOINTS) == 0:
            copies = [("learning", network), ("steady", steady.network)]
            if keeps:
                copies.append(("kept", kept.network))
            for (which, scored), name in product(copies, names):
                scenes = LESSONS[name](SCENES, encoder, scene_seed)
                score = evaluate(brain, scenes, scenes.decisions, acting(scored))
                rows.append({"wiring": wiring, "method": method, "teaching": teaching, "seed": seed,
                             "training_runs": batch * COPIES, "copy": which, "scored_on": name,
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
                f"{r['training_runs']} {r['scored_on']}: {r['success']:.1%}"
                for r in result if r["copy"] == "steady")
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
