import os
import torch

from core.connectivity import build_connectivity
from training.arena import HuntPracticeArena, LostPreyPracticeArena, TurnArena
from training.many import LateEncoder, ManyBrains, ManyTraceRL
from training.policy import evaluate, make_brain, make_encoder
from training.trace_rl import TraceRL


def test_one_brain_learns_exactly_like_trace_rl():
    base = build_connectivity(512)
    for wiring in (base, base.shuffled(3)):
        alone, batched = make_brain(wiring, 3), make_brain(wiring, 3)
        encoder = make_encoder(alone)
        many = ManyBrains([batched], encoder)
        one, all_ = TraceRL(alone, lr=1.5e-3), ManyTraceRL(many, lr=1.5e-3)
        for lesson in (TurnArena, LostPreyPracticeArena, TurnArena):
            torch.manual_seed(1)
            arena = lesson(16, encoder, 5)
            one.update(arena, arena.decisions)
            torch.manual_seed(1)
            all_.update([0], [lesson(16, LateEncoder(encoder), 5)])
        torch.testing.assert_close(many.strength[0], alone.synapses.strength, atol=2e-4, rtol=0)
        torch.testing.assert_close(many.bias[0], alone.neurons.bias, atol=2e-4, rtol=0)


def test_scoring_matches():
    brain = make_brain(build_connectivity(512), 2)
    encoder = make_encoder(brain)
    many = ManyBrains([brain, brain], encoder)
    expected = evaluate(brain, TurnArena(100, encoder, 9), 40)["success"]
    arenas = [TurnArena(100, LateEncoder(encoder), 9) for _ in range(2)]
    scores = many.evaluate(many.strength, many.bias, arenas)
    assert [abs(s["success"] - expected) < 0.03 for s in scores] == [True, True]


def test_brains_do_not_touch_each_other():
    nets = [make_brain(build_connectivity(512), s) for s in (1, 2)]
    encoder = make_encoder(nets[0])
    many = ManyBrains(nets, encoder)
    before = many.strength.clone()
    ManyTraceRL(many).update([1], [HuntPracticeArena(8, LateEncoder(encoder), 1)])
    assert torch.equal(before[0], many.strength[0]) and not torch.equal(before[1], many.strength[1])
