"""Try fixes for the hunt: stopping on the 60 cm line and never backing off.

Outside the repository, imports it. Development brain seeds and scenes only.
base        arachnet_settles as in the repository
edge        near and far neurons swap over within 4 cm instead of 10 cm
close       every second near neuron answers only below 40 cm ("too close")
close_room  close, plus a lesson in making room, taught between near_far and hunt
"""
import argparse, json, math, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import interfaces.sensory as sensory
from core.connectivity import INPUT_CHANNELS, INPUT_REGIONS, build_connectivity
from experiments.brain_rl import COPIES, SCENES, teach
from interfaces.motor import COMMANDS
from training.arena import HuntArena, NearFarArena, TurnArena, _unit
from training.policy import CommandReadout, as_drive, evaluate, hold, make_brain
from training.trace_rl import TraceRL

SCENE_SEED = 777_001
CLOSE_M, CLOSE_EDGE_M = 0.40, 0.03
STOP, BACK = COMMANDS.index("stop"), COMMANDS.index("backward")


class CloseEncoder(sensory.SensoryEncoder):
    @staticmethod
    def _layout(region, neurons):
        channel, preferred, spacing = sensory.SensoryEncoder._layout(region, neurons)
        channel[np.flatnonzero(channel == sensory._DISTANCE)[1::2]] = INPUT_CHANNELS + 1
        return channel, preferred, spacing

    def encode_arrays(self, *, distance_m, **fields):
        self._distance = np.asarray(distance_m)
        return super().encode_arrays(distance_m=distance_m, **fields)

    def _bumps(self, layout, bearing_rad, values):
        # The far channel is last, so 1 - far is near. Too close is scaled like near.
        close = 1 / (1 + np.exp((self._distance - CLOSE_M) / CLOSE_EDGE_M))
        present = values[..., 2] + values[..., 4]
        values = np.concatenate((values, (close * present)[..., None]), axis=-1)
        return sensory.SensoryEncoder._bumps(layout, bearing_rad, values)


class RoomArena(NearFarArena):
    """The object is near and may come closer: back off when it is too close, else wait."""

    decisions = 20
    steady = 0.6
    satisfying_reward = 0.83
    speed_m_s = (0.0, 0.05)

    def reset(self):
        super().reset()
        bearing = self._rng.uniform(-self._BEARING_RAD, self._BEARING_RAD, self.copies)
        self.position = self._rng.uniform(0.33, 0.52, self.copies)[:, None] * _unit(bearing)
        return self.observe()

    def _reward(self, command, before):
        self._right = command == np.where(before < CLOSE_M, BACK, STOP)
        # Within 2 cm of the border the sensors cannot tell, so both answers count.
        self._right |= (np.abs(before - CLOSE_M) < 0.02) & np.isin(command, (BACK, STOP))
        return self._right.astype(float)

    def rule(self):
        return np.where(self.distance < CLOSE_M, BACK, STOP)


CONDITIONS = {"base": (0.10, False, False), "edge": (0.04, False, False),
              "close": (0.10, True, False), "close_room": (0.10, True, True)}


@torch.inference_mode()
def watch(encoder, brain=None):
    arena = HuntArena(SCENES, encoder, SCENE_SEED)
    readout = CommandReadout(brain) if brain else None
    potential, obs, good, dist, cmds, seen = None, arena.observe(), [], [], [], []
    for _ in range(arena.decisions):
        before = arena.distance
        if brain:
            rates, potential = brain(*map(hold, as_drive(obs)), potential)
            c = readout.logits(rates.mean(1)).argmax(-1).numpy()
        else:
            c = arena.rule()
        obs, _ = arena.step(c)
        good.append(arena.succeeding); dist.append(before); cmds.append(c); seen.append(arena.in_view)
    good, dist, cmds, seen = map(np.array, (good, dist, cmds, seen))
    ok = good[-5:].mean(0) >= arena.steady
    end, lost = arena.distance[~ok], ~seen[-1][~ok]
    too_close = dist < 0.37
    n = max(1, (~ok).sum())
    return {"success": float(ok.mean()),
            "failed_out_of_view": float(lost.sum() / n),
            "failed_on_line_55_65cm": float(((np.abs(end - .6) <= .05) & ~lost).sum() / n),
            "failed_too_close_37cm": float(((end < .37) & ~lost).sum() / n),
            "failed_too_far": float(((end > .65) & ~lost).sum() / n),
            "backs_off_when_too_close": float((cmds[too_close] == BACK).mean()) if too_close.any() else None}


def run(job):
    name, seed, earlier, batches, folder = job
    torch.set_num_threads(1); torch.set_flush_denormal(True); torch.manual_seed(seed)
    began = time.time()
    edge, close, room = CONDITIONS[name]
    sensory.NEAR_EDGE_M = edge
    brain = make_brain(build_connectivity(), seed)
    encoder = (CloseEncoder if close else sensory.SensoryEncoder)(
        *(brain.input_size(r) for r in INPUT_REGIONS))
    learner = TraceRL(brain, settles=True)
    lessons = [TurnArena, NearFarArena, *([RoomArena] if room else []), HuntArena]
    arenas = [lesson(COPIES, encoder, seed) for lesson in lessons]
    for count in range(1, len(lessons)):
        for _ in teach(learner, arenas[:count], earlier, "mixed"):
            pass
    out = {"condition": name, "seed": seed, "curve": []}
    for batch in teach(learner, arenas, batches, "mixed"):
        if batch % (batches // 4) == 0:
            row = {"hunt_runs": batch * COPIES}
            last = batch == batches
            # Between checkpoints only the hunt is scored, on fewer scenes, to save time.
            for lesson in lessons if last else (HuntArena,):
                scenes = lesson(SCENES if last else 300, encoder, SCENE_SEED)
                row[lesson.__name__] = round(evaluate(brain, scenes, scenes.decisions)["success"], 4)
            out["curve"].append(row)
    out["watch"] = watch(encoder, brain)
    out["seconds"] = round(time.time() - began, 1)
    torch.save(brain.state_dict(), Path(folder) / f"{name}_{seed}.pt")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(6)))
    p.add_argument("--earlier", type=int, default=96)
    p.add_argument("--batches", type=int, default=192)
    p.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    folder = a.out.with_suffix(""); folder.mkdir(exist_ok=True)
    encoder = sensory.SensoryEncoder(64, 32)
    print("rule", watch(encoder), flush=True)
    arena = RoomArena(SCENES, encoder, SCENE_SEED); good = []
    total = 0
    for _ in range(arena.decisions):
        _, r = arena.step(arena.rule()); good.append(arena.succeeding); total += r.mean()
    print("rule room success", (np.mean(good[-5:], 0) >= arena.steady).mean(), "reward/decision", total / arena.decisions, flush=True)
    jobs = [(c, s, a.earlier, a.batches, str(folder)) for s in a.seeds for c in a.conditions]
    with ProcessPoolExecutor(a.workers) as pool, a.out.open("x") as file:
        for r in pool.map(run, jobs):
            file.write(json.dumps(r) + "\n"); file.flush()
            print(r["condition"], r["seed"], [c["HuntArena"] for c in r["curve"]], r["curve"][-1], r["watch"], r["seconds"], flush=True)


if __name__ == "__main__":
    main()
