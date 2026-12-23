import math

import numpy as np
import pytest
import torch

from core.connectivity import build_connectivity
from interfaces.motor import COMMANDS, MotorDecoder
from training.arena import HALF_VIEW_RAD, TURN_RAD_S, DECISION_S, HuntArena, NearFarArena, TurnArena
from training.policy import TEMPERATURE, CommandReadout, make_brain, make_encoder, measure
from training.ppo import PPO
from training.trace_rl import TraceRL


@pytest.fixture
def brain():
    torch.manual_seed(0)
    return make_brain(build_connectivity(), 0)


def place(arena, bearing, distance=1.0):
    arena.position = distance * np.stack((np.cos(bearing), np.sin(bearing)), axis=1)
    arena.velocity = np.zeros_like(arena.position)


def test_turning_left_brings_a_left_object_toward_the_front(brain):
    arena = TurnArena(2, make_encoder(brain), 0)
    place(arena, np.array([1.5, -1.5]))
    arena.step(np.full(2, COMMANDS.index("turn_left")))
    turned = np.array([1.5, -1.5]) - arena.bearing
    assert np.allclose(turned, TURN_RAD_S * DECISION_S, rtol=0.5) and (turned > 0).all()


def test_walking_forward_shortens_the_distance_to_an_object_ahead(brain):
    arena = TurnArena(1, make_encoder(brain), 0)
    place(arena, np.zeros(1))
    arena.step(np.array([COMMANDS.index("forward")]))
    assert arena.position[0, 0] < 1.0


def test_reward_needs_the_object_in_view(brain):
    arena = TurnArena(2, make_encoder(brain), 0)
    place(arena, np.array([0.0, HALF_VIEW_RAD + 0.1]))
    _, reward = arena.step(np.zeros(2, dtype=int))
    assert reward.tolist() == [1.0, 0.0]


def test_the_hand_written_rule_solves_the_arena(brain):
    arena = TurnArena(200, make_encoder(brain), 3)
    assert measure(arena, 40, lambda _: arena.rule())["success"] > 0.98


def test_training_scores_match_the_motor_decoder(brain):
    readout = CommandReadout(brain)
    rates = torch.rand(50, 2, brain.half_size, generator=torch.Generator().manual_seed(0))
    best = readout.logits(rates).argmax(-1)
    region = brain.regions["descending"]
    for row, command in zip(rates, best):
        assert MotorDecoder().decode(row[:, region].numpy()).action == COMMANDS[command]
    assert math.isfinite(TEMPERATURE)


def test_only_the_wrong_region_changes_fully(brain):
    learner = TraceRL(brain, right_share=0.3)
    support = torch.tensor([[0.5, -0.5, 0.0]])
    worse = learner.region_blame(support, torch.tensor([-1.0]))
    better = learner.region_blame(support, torch.tensor([1.0]))
    assert torch.allclose(worse, torch.tensor([[1.0, 0.3, 0.0]]))
    assert torch.allclose(better, torch.tensor([[0.3, 1.0, 0.0]]))


def test_messages_are_mirrored_between_the_two_sides(brain):
    feedback = TraceRL(brain).command_feedback()
    assert torch.allclose(feedback[:, 1], feedback[[0, 1, 2, 4, 3], 0], atol=1e-5)


def test_the_message_follows_the_real_effect_on_the_command(brain):
    """One sender above, so the ID scaling keeps the direction of the exact gradient."""
    learner, half = TraceRL(brain), brain.half_size
    action, output = brain.regions["action_selection"], brain.regions["descending"]
    rates = torch.zeros(1, 2, half, requires_grad=True)
    current = brain.synapses.current(brain.synapses.matrix(), rates)
    readout = learner.readout.weights[COMMANDS.index("turn_left")]
    (current[0][:, output] * readout).sum().backward()
    exact = rates.grad[0][:, action].flatten()
    message = learner.command_feedback()[COMMANDS.index("turn_left")][:, action].flatten()
    assert torch.cosine_similarity(message, exact, dim=0) > 0.999


@pytest.mark.parametrize("method", [TraceRL, PPO])
def test_learning_keeps_signs_and_changes_strengths(brain, method):
    before = brain.synapses.strength.detach().clone()
    reward = method(brain).update(TurnArena(8, make_encoder(brain), 0), 10)
    assert math.isfinite(reward)
    assert torch.isfinite(brain.synapses.strength).all()
    assert not torch.equal(before, brain.synapses.strength)
    signed = brain.synapses.sign != 0
    assert (brain.synapses.weight * brain.synapses.sign)[signed].min() >= 0


def test_danger_regions_wait_for_a_danger_signal(brain):
    before = brain.synapses.strength.detach().clone()
    learner = TraceRL(brain)
    learner.update(TurnArena(8, make_encoder(brain), 0), 10)
    changed = brain.synapses.strength != before
    assert changed[learner.synapse_signal == 0].any()
    assert not changed[learner.synapse_signal == 1].any()


def test_alertness_falls_when_results_repeat_and_returns_when_they_change(brain):
    learner = TraceRL(brain)
    for _ in range(40):
        learner._judge_results(0.7, 0.6)
    calm = learner.alertness
    learner._judge_results(0.3, 0.6)
    assert calm < 0.1 < learner.alertness


def test_boredom_needs_poor_and_steady_results(brain):
    poor, good = TraceRL(brain), TraceRL(brain)
    for _ in range(40):
        poor._judge_results(0.3, 0.6)
        good._judge_results(0.7, 0.6)
    assert good.boredom < 0.01 < poor.boredom
    support, worse = torch.tensor([[0.5, -0.5]]), torch.tensor([-1.0])
    assert torch.allclose(good.region_blame(support, worse), torch.tensor([[1.0, 0.3]]), atol=0.02)
    assert torch.allclose(poor.region_blame(support, worse), torch.tensor([[1.0, 1.0]]))


def test_hunting_pays_for_waiting_nearby_but_not_for_touching(brain):
    arena = HuntArena(3, make_encoder(brain), 0)
    arena.position = np.array([[0.5, 0.0], [1.2, 0.0], [0.3, 0.0]])
    arena.velocity = np.zeros((3, 2))
    _, reward = arena.step(np.zeros(3, dtype=int))
    assert reward[0] == 1.0 and 0 < reward[1] < 0.2 and reward[2] < 0


def test_the_hand_written_rule_hunts(brain):
    arena = HuntArena(200, make_encoder(brain), 3)
    assert measure(arena, arena.decisions, lambda _: arena.rule())["success"] > 0.75


def test_near_and_far_runs_want_different_commands(brain):
    arena = NearFarArena(200, make_encoder(brain), 0)
    near = arena.starts_near.copy()
    assert near.any() and not near.all() and arena.in_view.all()
    _, reward = arena.step(np.full(200, COMMANDS.index("stop")))
    assert (reward[near] == 1).all() and (reward[~near] == 0).all()
    assert measure(arena, arena.decisions - 1, lambda _: arena.rule())["success"] > 0.99
