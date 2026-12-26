import os
import torch

from core.connectivity import build_connectivity
from training.arena import HuntPracticeArena, LostPreyPracticeArena, TurnArena
from training.many import LateEncoder, ManyBrains, ManyEProp, ManyTraceRL
from training.policy import evaluate, make_brain, make_encoder
from training.ppo import PPO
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


def test_several_brains_learn_exactly_like_single_ones(monkeypatch):
    copies, calls = 16, [0]

    def draw(chances, *_, **__):  # the same luck for every brain
        luck = torch.rand(copies, generator=torch.Generator().manual_seed(calls[0]))
        calls[0] += 1
        luck = luck.repeat(len(chances) // copies)[:, None]
        return (chances.cumsum(-1) < luck).sum(-1, keepdim=True).clamp(max=chances.shape[-1] - 1)

    monkeypatch.setattr(torch, "multinomial", draw)
    seeds, base = (1, 2, 3), build_connectivity(512)
    single = [make_brain(base, s) for s in seeds]
    encoder = make_encoder(single[0])
    many = ManyBrains([make_brain(base, s) for s in seeds], encoder)
    together, alone = ManyTraceRL(many, lr=1.5e-3), [TraceRL(b, lr=1.5e-3) for b in single]
    for number, lesson in enumerate((TurnArena, TurnArena, LostPreyPracticeArena)):
        for seed, learner in zip(seeds, alone):
            calls[0] = 100 * number
            learner.update(lesson(copies, encoder, seed), lesson.decisions)
        calls[0] = 100 * number
        together.update(range(3), [lesson(copies, LateEncoder(encoder), s) for s in seeds])
    strength = torch.stack([b.synapses.strength.detach() for b in single])
    torch.testing.assert_close(many.strength, strength, atol=1e-5, rtol=0)


def test_eprop_brains_learn_exactly_like_single_ones(monkeypatch):
    from experiments.brain_rl import EProp

    copies, calls = 16, [0]

    def draw(chances, *_, **__):  # the same luck for every brain
        luck = torch.rand(copies, generator=torch.Generator().manual_seed(calls[0]))
        calls[0] += 1
        luck = luck.repeat(len(chances) // copies)[:, None]
        return (chances.cumsum(-1) < luck).sum(-1, keepdim=True).clamp(max=chances.shape[-1] - 1)

    monkeypatch.setattr(torch, "multinomial", draw)
    seeds, base = (1, 2, 3), build_connectivity(512)
    single = [make_brain(base, s) for s in seeds]
    encoder = make_encoder(single[0])
    many = ManyBrains([make_brain(base, s) for s in seeds], encoder)
    # With some feedback draws, rounding tips a neuron over its threshold in one version only;
    # in double precision both versions agree for those draws too.
    torch.manual_seed(1)
    alone, together = [EProp(b) for b in single], ManyEProp(many)
    together.feedback = torch.stack([one.feedback for one in alone])
    before = many.strength.clone()
    for number, lesson in enumerate((TurnArena, TurnArena, LostPreyPracticeArena)):
        for seed, learner in zip(seeds, alone):
            calls[0] = 100 * number
            learner.update(lesson(copies, encoder, seed), lesson.decisions)
        calls[0] = 100 * number
        together.update(range(3), [lesson(copies, LateEncoder(encoder), s) for s in seeds])
    strength = torch.stack([b.synapses.strength.detach() for b in single])
    assert (many.strength - before).abs().max() > 0.01
    torch.testing.assert_close(many.strength, strength, atol=1e-5, rtol=0)


def test_inborn_compass_does_not_change(monkeypatch):
    monkeypatch.setenv("COMPASS", "fixed")
    base = build_connectivity(512)
    for wiring in (base, base.shuffled(3)):
        alone, batched = make_brain(wiring, 3), make_brain(wiring, 3)
        encoder = make_encoder(alone)
        many = ManyBrains([batched], encoder)
        inborn = many.regions["arcuate_body"]
        ours = (many.target[0] >= inborn.start) & (many.target[0] < inborn.stop)
        TraceRL(alone).update(TurnArena(16, encoder, 5), TurnArena.decisions)
        ManyTraceRL(many).update([0], [TurnArena(16, LateEncoder(encoder), 5)])
        for strength, bias in ((alone.synapses.strength, alone.neurons.bias),
                               (many.strength[0], many.bias[0])):
            moved = strength != batched.synapses.strength
            assert not moved[ours].any() and moved[~ours].float().mean() > 0.5
            assert (bias[inborn] == 0).all() and (bias != 0).any()


def test_quiet_senses_never_fire_by_themselves(monkeypatch):
    monkeypatch.setenv("QUIET", "on")
    wiring = build_connectivity(512)
    alone, batched = make_brain(wiring, 3), make_brain(wiring, 3)
    encoder = make_encoder(alone)
    many = ManyBrains([batched], encoder)
    TraceRL(alone).update(TurnArena(16, encoder, 5), TurnArena.decisions)
    ManyTraceRL(many).update([0], [TurnArena(16, LateEncoder(encoder), 5)])
    by_ppo = make_brain(wiring, 3)
    PPO(by_ppo).update(TurnArena(16, encoder, 5), TurnArena.decisions)
    senses = slice(0, many.regions["leg_input"].stop)
    for bias in (alone.neurons.bias, many.bias[0], by_ppo.neurons.bias):
        assert (bias[senses] == 0).all() and (bias[senses.stop:] != 0).any()
