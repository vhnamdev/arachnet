"""Train several brains of the same kind at once, on a GPU if there is one.

Same lessons, order, practice, scenes and scoring as `experiments.brain_rl.run`, for our own
learning rule only. The wiring is spider, random_inside, random, random_compass (all is redrawn
but the inputs of the inborn compass), or one route such as "motion_input>arcuate_body", which is
then the only one that is redrawn inside its regions.
The luck of all brains comes from one generator, so `--draw` repeats a run with other luck.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from core.connectivity import build_connectivity
from experiments.brain_rl import COPIES, LESSONS, PRACTICE, Weakest, step_share
from training.many import LateEncoder, ManyBrains, ManyTraceRL
from training.policy import make_brain, make_encoder


def wire(wiring: str, seed: int):
    base = build_connectivity()
    if wiring == "spider":
        return base
    route = tuple(wiring.split(">")) if ">" in wiring else None
    return base.shuffled(
        seed, within_regions=route is not None or wiring == "random_inside", only=route,
        keep="arcuate_body" if wiring == "random_compass" else None)


def train(wiring: str, seeds: list[int], *, names=tuple(LESSONS), earlier_batches=96, batches=576,
          checkpoints=18, scenes=1000, scene_seed=999_001, device="cpu", report=print):
    """Return the score rows, the trained brains and their steady copies."""
    nets = [make_brain(wire(wiring, s), s) for s in seeds]
    encoder = make_encoder(nets[0])
    brains, late = ManyBrains(nets, encoder, device), LateEncoder(encoder)
    learner, everyone = ManyTraceRL(brains), range(len(seeds))
    arenas = [[PRACTICE.get(n, LESSONS[n])(COPIES, late, s) for n in names] for s in seeds]
    weakest, full, rows = [Weakest(s) for s in seeds], learner.lr, []

    def practice(wanted: list[int]) -> None:
        # Brains that practice the same lesson play together.
        for lesson in sorted(set(wanted)):
            group = [n for n in everyone if wanted[n] == lesson]
            learner.update(group, [arenas[n][lesson] for n in group])
            for n in group:
                weakest[n].note(lesson, arenas[n][lesson])

    for newest in range(len(names)):
        last = newest == len(names) - 1
        steady = [brains.strength.clone(), brains.bias.clone()]
        for batch in range(batches if last else earlier_batches):
            pool = list(range(newest + 1 if last else newest))
            if last:
                learner.lr = full * step_share(batch, batches)
            practice([weakest[n].pick(pool) if last and newest else newest for n in everyone])
            if newest:
                practice([weakest[n].pick(pool) for n in everyone])
            if not last:
                continue
            for mine, now in zip(steady, (brains.strength, brains.bias)):
                mine.lerp_(now, 0.03)
            done = batch + 1
            if done % (batches // checkpoints):
                continue
            for copy, parts in (("learning", (brains.strength, brains.bias)), ("steady", steady)):
                for name in names:
                    tests = [LESSONS[name](scenes, late, scene_seed) for _ in seeds]
                    for seed, score in zip(seeds, brains.evaluate(*parts, tests)):
                        rows.append({"wiring": wiring, "method": "arachnet", "seed": seed,
                                     "training_runs": done * COPIES, "copy": copy,
                                     "scored_on": name, "success": round(score["success"], 4)})
            report(f"{done * COPIES} runs")
    return rows, brains, steady


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiring", default="spider")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(50, 60)))
    parser.add_argument("--draw", type=int, default=0, help="which luck the brains get")
    parser.add_argument("--batches", type=int, default=576, help="a multiple of 32")
    parser.add_argument("--scene-seed", type=int, default=999_001)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.batches < 32 or args.batches % 32:
        parser.error("--batches must be a multiple of 32")
    torch.manual_seed(args.draw)
    rows, _, _ = train(
        args.wiring, args.seeds, batches=args.batches, checkpoints=args.batches // 32,
        scene_seed=args.scene_seed, device="cuda" if torch.cuda.is_available() else "cpu",
        report=lambda text: print(text, flush=True))
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
