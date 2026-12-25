"""Check that the brain core can learn to act on a cue after it disappears.

The cue is synthetic: motion marks a bearing on one side and detail marks one of four
arbitrary patterns, each paired with an action. This tests the code, not spider behavior.
"""

import argparse
import time

import torch
from torch.nn.functional import cross_entropy

from core.connectivity import ACTIONS, build_connectivity
from core.network import BrainNetwork


CUE_S, DELAY_S, ANSWER_S = 0.3, 0.4, 0.1


def make_trials(net: BrainNetwork, count: int, generator: torch.Generator, *, noise: float = 0.2):
    """Return drives and labels numbered as side * len(ACTIONS) + action."""
    side = torch.randint(2, (count,), generator=generator)
    action = torch.randint(len(ACTIONS), (count,), generator=generator)
    places = {
        "motion_input": torch.rand(count, generator=generator),
        "detail_input": (action + 0.5) / len(ACTIONS),
    }
    cue = round(CUE_S / net.dt)
    steps = cue + round((DELAY_S + ANSWER_S) / net.dt)
    drives = []
    for name, place in places.items():
        neurons = net.input_size(name)
        preferred = (torch.arange(neurons) + 0.5) / neurons
        bump = torch.exp(-0.5 * ((preferred - place[:, None]) / 0.08) ** 2)
        drive = noise * torch.randn(count, steps, 2, neurons, generator=generator)
        drive[torch.arange(count), :cue, side] += 1.5 * bump[:, None]
        drives.append(drive)
    # The body does not move here, so the legs feel nothing.
    drives.append(torch.zeros(count, steps, 2, net.input_size("leg_input")))
    return *drives, side * len(ACTIONS) + action


def answer(net: BrainNetwork, *drives) -> torch.Tensor:
    rates, _ = net(*drives)
    return net.action_rates(rates)[:, -round(ANSWER_S / net.dt):].mean(1).flatten(1)


def train(size: int, seed: int, updates: int, *, shuffled: bool, inputs: int | None) -> dict:
    wiring = build_connectivity(size, inputs_per_neuron=inputs, seed=seed)
    net = BrainNetwork(wiring.shuffled(seed) if shuffled else wiring, seed=seed)
    training = torch.Generator().manual_seed(seed)
    held_out = make_trials(net, 1000, torch.Generator().manual_seed(100_000 + seed))
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)

    def accuracy() -> float:
        with torch.inference_mode():
            *drives, label = held_out
            return (answer(net, *drives).argmax(1) == label).float().mean().item()

    before, start = accuracy(), time.perf_counter()
    for _ in range(updates):
        *drives, label = make_trials(net, 64, training)
        loss = cross_entropy(10 * answer(net, *drives), label)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
    return {"connections": len(wiring.target), "before": before, "after": accuracy(),
            "seconds": time.perf_counter() - start}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--inputs", type=int, help="sources per neuron, full wiring if omitted")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--shuffled", action="store_true", help="use the random-wiring control")
    args = parser.parse_args()
    for seed in args.seeds:
        result = train(args.size, seed, args.updates, shuffled=args.shuffled, inputs=args.inputs)
        print(f"size {args.size} seed {seed} {'shuffled' if args.shuffled else 'anatomy'}: "
              f"{result['connections']} strengths, held-out accuracy {result['before']:.1%} -> "
              f"{result['after']:.1%} (chance 12.5%), {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
