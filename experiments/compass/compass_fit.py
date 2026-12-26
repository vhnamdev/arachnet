"""Fit the inborn strengths of the arcuate compass (the constants in core/connectivity.py).

A ring of 16 columns, each with one cell that holds a direction and two that answer to turning,
is simulated without the rest of the brain. Only tracking is fitted: a target is seen for one
second and stays hidden while the body turns at 0.6 to 1.25 times the measured speed, with a stop
and sometimes a second target. No reward and no lesson is used.

`eye_drive.npy` holds what the eyes send into the 16 columns for bearings from -180 to 177
degrees in steps of 3, averaged over 200 targets each on the untrained brain. The start is the
result of an earlier fit. Of four fits (seeds 1 to 4, rates 0.004, 0.01, 0.02, 0.01) the first
pointed best in the untrained brain and was taken.

Usage: python -m experiments.compass.compass_fit OUT [--seed 1] [--steps 350] [--rate 0.004]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

COLUMNS = 16
DT_S = 0.04
LEAK = 1 - math.exp(-DT_S / 0.2)
SEEN_STEPS = 25
FULL_TURN_RAD_S = math.radians(30)
USUAL_TURN_RAD_S = math.radians(23.5)
START = {
    "hold_excitation": 0.8378468751907349, "hold_inhibition": 0.2441159039735794,
    "hold_width": 0.5396388173103333, "push_excitation": 0.6249786615371704,
    "push_width": 0.9686889052391052, "push_shift": 0.9717501401901245,
    "push_inhibition": 0.039510443806648254, "copy_excitation": 0.7128019332885742,
    "copy_width": 0.16980621218681335, "copy_inhibition": 0.33345678448677063,
    "turn_excitation": 1.0778039693832397, "turn_inhibition": 0.6774973273277283,
}

BEARINGS = (torch.arange(COLUMNS) + 0.5) * (math.tau / COLUMNS)
EYE_DRIVE = torch.tensor(np.load(Path(__file__).with_name("eye_drive.npy")), dtype=torch.float32)


def wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


APART = wrap(BEARINGS[:, None] - BEARINGS[None, :])  # target minus source


def eye(bearing):
    """Interpolate the measured drive between two neighbouring bearings."""
    place = (bearing.rad2deg() + 180) / 3 % len(EYE_DRIVE)
    below = place.floor().long()
    share = (place - below)[:, None]
    following = EYE_DRIVE[(below + 1) % len(EYE_DRIVE)]
    return EYE_DRIVE[below % len(EYE_DRIVE)] * (1 - share) + following * share


def links(p):
    def hill(apart, name):
        return p[f"{name}_excitation"] * torch.exp(-0.5 * (apart / p[f"{name}_width"]) ** 2) \
            - p[f"{name}_inhibition"]

    # Turning left moves whatever was seen to the right: its bearing falls.
    return (hill(APART, "hold"), hill(wrap(APART + p["push_shift"]), "push"),
            hill(wrap(APART - p["push_shift"]), "push"), hill(APART, "copy"))


def simulate(p, bearing, turn, seen, offset, second, second_at):
    """Return the activity that holds the direction, and the true bearing, at every step."""
    hold_hold, left_hold, right_hold, hold_turn = links(p)
    hold = left = right = torch.zeros(len(bearing), COLUMNS)
    activity, truth = [], []
    for step in range(turn.shape[1]):
        speed = turn[:, step]
        bearing = torch.where(second_at == step, second, bearing)
        bearing = wrap(bearing - speed * DT_S)
        seen_drive = seen[:, step, None] * eye(bearing + 0.0052 * offset)
        rate_hold, rate_left, rate_right = (
            torch.tanh(torch.relu(part)) for part in (hold, left, right))
        to_left, to_right = (
            torch.tanh(1.5 * (way * speed / FULL_TURN_RAD_S).clamp(0, 1))[:, None]
            for way in (1, -1))
        copied = rate_hold @ hold_turn.T
        hold = hold + LEAK * (rate_hold @ hold_hold.T + rate_left @ left_hold.T
                              + rate_right @ right_hold.T + seen_drive - hold)
        left = left + LEAK * (copied + p["turn_excitation"] * to_left
                              - p["turn_inhibition"] * to_right - left)
        right = right + LEAK * (copied + p["turn_excitation"] * to_right
                                - p["turn_inhibition"] * to_left - right)
        activity.append(torch.tanh(torch.relu(hold)))
        truth.append(bearing)
    return torch.stack(activity, 1), torch.stack(truth, 1)


def scenes(count=96, steps=225):
    bearing = (torch.rand(count) * 2 - 1) * math.pi
    seen = torch.zeros(count, steps)
    seen[:, :SEEN_STEPS] = 1
    speed = USUAL_TURN_RAD_S * (0.6 + 0.65 * torch.rand(count))
    speed = speed * torch.randint(-1, 2, (count,)).float()
    stop_at = torch.randint(0, 100, (count,))[:, None]
    stop_for = torch.randint(20, 120, (count,))[:, None]
    step = torch.arange(steps)
    stopped = (step >= stop_at) & (step < stop_at + stop_for)
    noise = 1 + 0.1 * torch.randn(count, steps // 5 + 1).repeat_interleave(5, 1)[:, :steps]
    turn = torch.where(stopped, 0.0, speed[:, None].repeat(1, steps)) * noise
    again, at = torch.rand(count) < 0.3, torch.randint(80, 150, (count,))
    second = (torch.rand(count) * 2 - 1) * math.pi
    second_seen = (step >= at[:, None]) & (step < at[:, None] + SEEN_STEPS)
    seen = torch.where(again[:, None] & second_seen, 1.0, seen)
    return bearing, turn, seen, torch.randn(count), second, torch.where(again, at, -1)


def loss_and_error(p, scene):
    activity, truth = simulate(p, *scene)
    x, y = (activity * BEARINGS.cos()).sum(-1), (activity * BEARINGS.sin()).sum(-1)
    pointed, height = torch.atan2(y, x), activity.amax(-1)
    sharpness = torch.sqrt(x * x + y * y + 1e-8) / (activity.sum(-1) + 1e-6)
    second_at, step = scene[-1][:, None], torch.arange(truth.shape[1])
    settling = (second_at >= 0) & (step >= second_at) & (step < second_at + SEEN_STEPS)
    counts = (step >= SEEN_STEPS) & ~settling
    loss = ((1 - torch.cos(pointed - truth)) * counts).sum() / counts.sum() * 60
    # The hill should be of middling height and narrow, so that others can read it.
    loss = loss + ((0.6 - height).clamp(min=0) ** 2 * counts).mean() * 5
    loss = loss + ((0.6 - sharpness).clamp(min=0) ** 2).mean() * 5
    loss = loss + ((height - 0.85).clamp(min=0) ** 2).mean() * 5
    return loss, (wrap(pointed - truth).abs() * counts).sum() / counts.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--rate", type=float, default=0.004)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    size = {name: torch.nn.Parameter(torch.tensor(value).log()) for name, value in START.items()}
    optimizer = torch.optim.Adam(size.values(), lr=args.rate)
    for step in range(args.steps):
        loss, error = loss_and_error({n: v.exp() for n, v in size.items()}, scenes())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(size.values(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == args.steps - 1:
            print(step, f"loss {loss.item():.3f}", f"error {math.degrees(error.item()):.1f} deg",
                  flush=True)
    args.out.write_text(json.dumps({n: round(v.exp().item(), 4) for n, v in size.items()}, indent=2))


if __name__ == "__main__":
    main()
