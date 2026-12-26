"""Train several brains of the same kind at once and write one result file per seed.

Same lessons, order, scenes and scoring as `experiments.brain_rl.run`.
Usage: python -m experiments.many_brains OUT TAG WIRING LR SEED [SEED ...]
"""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from core.connectivity import build_connectivity
from experiments.brain_rl import COPIES, LESSONS, PRACTICE, KeptCopy, step_share
from training.many import LateEncoder, ManyBrains, ManyEProp, ManyTraceRL
from training.policy import make_brain, make_encoder


def train(wiring, seeds, *, lr=1.5e-3, names=tuple(LESSONS), earlier=96, batches=192,
          checkpoints=6, scenes=500, scene_seed=999_001, weak=True, device="cpu", report=print):
    base = build_connectivity(int(os.environ.get("SIZE", 512)))
    # "motion_input>arcuate_body" redraws that one route and keeps the rest of the spider.
    route = tuple(wiring.split(">")) if ">" in wiring else None
    drawn = [base if wiring == "spider" else base.shuffled(
        s, within_regions=route is not None or wiring == "random_inside", only=route,
        keep="arcuate_body" if wiring == "random_compass" else None) for s in seeds]
    nets = [make_brain(c, s) for c, s in zip(drawn, seeds)]
    encoder = make_encoder(nets[0])
    brains, late = ManyBrains(nets, encoder, device), LateEncoder(encoder)
    # Draft switch: which learning rule, "arachnet" or "eprop".
    method = os.environ.get("METHOD", "arachnet")
    learner, everyone = {"arachnet": ManyTraceRL, "eprop": ManyEProp}[method](
        brains, lr=lr, curiosity=float(os.environ.get("CUR", 0.03))), range(len(seeds))
    arenas = [[PRACTICE.get(n, LESSONS[n])(COPIES, late, s) for n in names] for s in seeds]
    marks = [{} for _ in seeds]
    draw = [np.random.default_rng(s) for s in seeds]
    steady = None

    def weakest(net, pool):
        need = np.array([max(0.1, 1 - marks[net].get(i, 0.0)) for i in pool])
        return pool[draw[net].choice(len(pool), p=need / need.sum())]

    def practice(wanted):
        # Brains that practice the same lesson play together.
        for lesson in sorted(set(wanted)):
            group = [n for n in everyone if wanted[n] == lesson]
            learner.update(group, [arenas[n][lesson] for n in group])
            for n in group:
                mark = float(np.mean(arenas[n][lesson].succeeding))
                marks[n][lesson] = 0.8 * marks[n].get(lesson, mark) + 0.2 * mark

    def score(copy, count, seed):
        return {n: [x["success"] for x in brains.evaluate(
            *copy, [LESSONS[n](count, late, seed) for _ in seeds])] for n in names}

    kept, best, rows = None, None, []
    for known in range(1, len(names) + 1):
        last = known == len(names)
        if last:
            steady = [brains.strength.clone(), brains.bias.clone()]
        for batch in range(batches if last else earlier):
            learner.lr = lr * step_share(batch, batches) if last else lr
            pool, newest = list(range(known if last else known - 1)), known - 1
            practice([weakest(n, pool) if weak and last and known > 1 else newest for n in everyone])
            if known > 1:
                practice([weakest(n, pool) if weak else batch % newest for n in everyone])
            if not last:
                continue
            for mine, now in zip(steady, (brains.strength, brains.bias)):
                mine.lerp_(now, 0.03)
            done = batch + 1
            if done % KeptCopy.EVERY == 0:
                fresh = np.array(list(score(steady, KeptCopy.SCENES, KeptCopy.SEED).values()))
                if best is None:
                    kept, best = [x.clone() for x in steady], fresh
                else:
                    better = (fresh.mean(0) >= best.mean(0) + KeptCopy.RISE) & (
                        fresh >= best - KeptCopy.LOSS).all(0)
                    best = np.where(better, fresh, best)
                    for mine, now in zip(kept, steady):
                        mine[torch.as_tensor(better, device=mine.device)] = now[
                            torch.as_tensor(better, device=mine.device)]
            if done % (batches // checkpoints) == 0:
                copies = {"learning": (brains.strength, brains.bias), "steady": steady}
                if kept is not None:
                    copies["kept"] = kept
                for copy, parts in copies.items():
                    for name, values in score(parts, scenes, scene_seed).items():
                        rows += [{"wiring": wiring, "method": method, "seed": s,
                                  "training_runs": done * COPIES, "copy": copy, "scored_on": name,
                                  "success": round(v, 4)} for s, v in zip(seeds, values)]
                report(f"{done * COPIES} runs")
    return rows, brains, steady, kept


if __name__ == "__main__":
    out, tag, wiring, lr, *seeds = sys.argv[1:]
    torch.manual_seed(int(seeds[0]))
    torch.set_num_threads(1)
    names = tuple(os.environ.get("LES", ",".join(LESSONS)).split(","))
    rows, brains, steady, kept = train(
        wiring, [int(s) for s in seeds], lr=float(lr), names=names, weak=len(names) > 2,
        batches=int(os.environ.get("BATCHES", 192)), checkpoints=int(os.environ.get("BATCHES", 192)) // 32,
        device="cuda" if torch.cuda.is_available() else "cpu",
        report=lambda text: print(text, flush=True))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i, seed in enumerate(int(s) for s in seeds):
        torch.save({n: [p[i].cpu() for p in c] for n, c in
                    (("steady", steady), ("kept", kept))}, out / f"{tag}.{seed}.pt")
        lines = [json.dumps({"tag": tag, **r}) for r in rows if r["seed"] == seed]
        (out / f"{tag}.{seed}.jsonl").write_text("\n".join(lines) + "\n")
