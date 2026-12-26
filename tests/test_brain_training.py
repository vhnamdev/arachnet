import math

import numpy as np
import pytest
import torch

from core.connectivity import build_connectivity
from interfaces.motor import COMMANDS, MotorDecoder
from training.arena import (
    DECISION_S, HALF_VIEW_RAD, NEAR_M, REWARD_KINDS, TURN_RAD_S, DistanceArena, HuntArena,
    HuntPracticeArena, LostPreyArena, LostPreyPracticeArena, TurnArena,
)
from training.policy import (
    READ_STEPS, TEMPERATURE, CommandReadout, make_brain, make_encoder, measure, value_features,
)
from training.gru import PPOGRU, gru_act
from training.ppo import PPO
from training.steady import SteadyCopy
from training.trace_rl import TraceRL, _slope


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
    arena.step(np.zeros(2, dtype=int))
    assert arena.kinds[:, REWARD_KINDS.index("lesson")].tolist() == [1.0, 0.0]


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


def test_the_message_is_the_exact_gradient_through_time_when_silence_is_deaf(brain, monkeypatch):
    """Compare with backpropagation through the last two decisions."""
    monkeypatch.setattr("training.trace_rl._SILENT_SLOPE", 0.0)
    learner, half = TraceRL(brain), brain.half_size
    generator = torch.Generator().manual_seed(0)
    potential = torch.randn(3, 2, half, generator=generator)
    external = 0.5 * torch.randn(3, 2, half, generator=generator)
    chosen = torch.randn(3, len(COMMANDS), generator=generator)
    matrix = brain.synapses.matrix().detach().to_dense().requires_grad_()
    rates, slopes = [brain.neurons.rate(potential)], []
    for _ in range(learner.message_steps):
        both = torch.cat((rates[-1], rates[-1].flip(1)), -1)
        potential = brain.neurons(potential, both @ matrix.T + external)
        rates.append(brain.neurons.rate(potential))
        slopes.append(_slope(potential, rates[-1]).detach())
    mean_rate = torch.stack(rates[-READ_STEPS:]).mean(0)
    drives = learner.readout.logits(mean_rate) * TEMPERATURE
    (drives * chosen).sum().backward()

    rates = [rate.detach() for rate in rates]
    dense = matrix.detach()
    pushes, sources, influence = learner.message(chosen, slopes, rates, dense)
    change = pushes.reshape(-1, half).T @ sources.reshape(-1, 2 * half)
    assert change.abs().max() > 0
    assert torch.allclose(change, matrix.grad, rtol=1e-3, atol=1e-6)
    assert torch.allclose(pushes.sum((0, 1, 2)), brain.neurons.bias.grad, rtol=1e-3, atol=1e-6)
    mirrored = learner.message(
        chosen[:, [0, 1, 2, 4, 3]], [slope.flip(1) for slope in slopes],
        [rate.flip(1) for rate in rates], dense)
    assert torch.allclose(mirrored[2], influence.flip(1), rtol=1e-3, atol=1e-6)


def test_blame_judges_the_region_first_and_then_squares_each_neuron(brain):
    learner = TraceRL(brain, right_share=0.0)
    influence = torch.zeros(1, 1, 2, brain.half_size)
    wrong, right = brain.regions["arcuate_body"], brain.regions["action_selection"]
    influence[..., wrong] = 1.0
    influence[..., wrong.start] = 2.0
    influence[..., right] = -1.0
    # Everything the first region argued for turned out worse than usual.
    size = learner.blame(influence, torch.full((1, 1, 1), -1.0))
    assert size[wrong.start] == 1.0
    assert torch.allclose(size[wrong][1:], torch.tensor(0.25))
    assert (size[right] == 0).all()
    assert (size[brain.regions["motion_input"]] == 1).all()
    # Half of the influence was wrong, which is less than the share that counts in full.
    influence[..., 1, wrong] *= -1
    half_wrong = learner.blame(influence, torch.full((1, 1, 1), -1.0))
    assert half_wrong[wrong.start] == pytest.approx(0.5 / 0.8)


def test_one_kind_of_reward_cannot_hide_a_mistake_in_another(brain):
    learner = TraceRL(brain, right_share=0.0)
    influence, region = torch.ones(1, 1, 2, brain.half_size), brain.regions["arcuate_body"]
    assert learner.blame(influence, torch.tensor([[[1.0]]]))[region].max() == 0
    assert learner.blame(influence, torch.tensor([[[1.0, -1.0]]]))[region].min() > 0


@pytest.mark.parametrize("method", [TraceRL, PPO])
def test_learning_keeps_signs_and_changes_strengths(brain, method):
    before = brain.synapses.strength.detach().clone()
    reward = method(brain).update(TurnArena(8, make_encoder(brain), 0), 10)
    assert math.isfinite(reward)
    assert torch.isfinite(brain.synapses.strength).all()
    assert not torch.equal(before, brain.synapses.strength)
    signed = brain.synapses.sign != 0
    assert (brain.synapses.weight * brain.synapses.sign)[signed].min() >= 0


def test_the_expected_reward_reads_every_neuron_and_ignores_the_side(brain):
    rates = torch.rand(3, 2, brain.half_size)
    features = value_features(brain, rates)
    assert torch.equal(features, value_features(brain, rates.flip(1)))
    for neuron in range(brain.half_size):
        louder = rates.clone()
        louder[:, 0, neuron] += 1
        assert not torch.equal(features, value_features(brain, louder))


def test_reward_reaches_the_mushroom_body(brain):
    before = brain.synapses.strength.detach().clone()
    TraceRL(brain).update(TurnArena(8, make_encoder(brain), 0), 10)
    target, region = brain.synapses.index[0], brain.regions["mushroom_output"]
    changed = brain.synapses.strength != before
    assert changed[(target >= region.start) & (target < region.stop)].any()


def test_alertness_falls_when_results_repeat_and_returns_when_they_change(brain):
    learner = TraceRL(brain)
    for _ in range(40):
        learner._judge_results(1.0)
    calm = learner.alertness
    learner._judge_results(0.3)
    assert calm < 0.1 < learner.alertness


def test_boredom_needs_poor_and_steady_results(brain):
    poor, good = TraceRL(brain), TraceRL(brain)
    for _ in range(40):
        poor._judge_results(0.3)
        good._judge_results(1.0)
    assert good.boredom < 0.01 < poor.boredom


def test_a_settling_brain_calms_down_only_in_the_lesson_that_goes_well(brain):
    learner = TraceRL(brain)
    for _ in range(40):
        learner.alertness, learner.usual_reward = learner.lessons.get("good", (1.0, 0.0))
        learner._judge_results(1.0)
        learner.lessons["good"] = learner.alertness, learner.usual_reward
        learner.alertness, learner.usual_reward = learner.lessons.get("poor", (1.0, 0.0))
        learner._judge_results(0.2)
        learner.lessons["poor"] = learner.alertness, learner.usual_reward
    assert learner.lessons["good"][0] == pytest.approx(0.05)
    assert learner.lessons["poor"][0] == pytest.approx(0.8, abs=0.02)


def test_every_kind_of_reward_is_reported_and_they_add_up(brain):
    arena = HuntArena(5, make_encoder(brain), 0)
    # Behind on the left, behind on the left, at the edge of the view, far ahead, touching.
    arena.position = np.array([
        [-1.0, 0.5], [-1.0, 0.5],
        1.0 * np.array([np.cos(HALF_VIEW_RAD - 0.01), np.sin(HALF_VIEW_RAD - 0.01)]),
        [1.2, 0.0], [0.3, 0.0]])
    arena.velocity = np.zeros((5, 2))
    commands = ["turn_left", "turn_right", "turn_right", "stop", "stop"]
    _, reward = arena.step(np.array([COMMANDS.index(name) for name in commands]))
    kinds = dict(zip(REWARD_KINDS, arena.kinds.T))
    assert np.allclose(sum(kinds.values()), reward)
    assert kinds["turning"][0] == -kinds["turning"][1] > 0
    assert (np.flatnonzero(kinds["losing"]) == [2]).all()
    assert (np.flatnonzero(kinds["idling"]) == [3]).all()
    assert (np.flatnonzero(kinds["touch"]) == [4]).all()


def test_hunting_pays_for_waiting_nearby_but_not_for_touching(brain):
    arena = HuntArena(3, make_encoder(brain), 0)
    arena.position = np.array([[0.5, 0.0], [1.2, 0.0], [0.3, 0.0]])
    arena.velocity = np.zeros((3, 2))
    _, reward = arena.step(np.zeros(3, dtype=int))
    # Standing still far away costs more than seeing the object earns.
    assert reward[0] == 1.0 and -0.2 < reward[1] < 0 and reward[2] < 0


def test_standing_still_just_outside_the_border_never_pays(brain):
    arena = HuntArena(1, make_encoder(brain), 0)
    arena.position, arena.velocity = np.array([[0.62, 0.0]]), np.zeros((1, 2))
    _, reward = arena.step(np.zeros(1, dtype=int))
    assert reward[0] < 0


def test_the_hand_written_rule_hunts(brain):
    arena = HuntArena(200, make_encoder(brain), 3)
    assert measure(arena, arena.decisions, lambda _: arena.rule())["success"] > 0.75


def test_the_distance_lesson_has_three_right_answers(brain):
    arena = DistanceArena(4, make_encoder(brain), 0)
    arena.starts_far = np.array([False, False, False, True])
    # Too close, too close, near, far.
    arena.position = np.array([[0.31, 0.0], [0.31, 0.0], [0.5, 0.0], [1.3, 0.0]])
    arena.velocity = np.zeros((4, 2))
    commands = ["stop", "backward", "stop", "forward"]
    arena.step(np.array([COMMANDS.index(name) for name in commands]))
    assert arena.kinds[:, REWARD_KINDS.index("lesson")].tolist() == [0.0, 1.0, 1.0, 1.0]


def test_backing_off_stays_right_until_the_safe_distance_only_after_being_too_close(brain):
    arena = DistanceArena(3, make_encoder(brain), 0)
    arena.starts_far = np.zeros(3, dtype=bool)
    backward = np.full(3, COMMANDS.index("backward"))
    lesson = REWARD_KINDS.index("lesson")
    # Was too close, never too close, reached the safe distance.
    for distances, paid in (([0.38, 0.45, 0.38], [1.0, 0.0, 1.0]),
                            ([0.45, 0.45, 0.52], [1.0, 0.0, 0.0]),
                            ([0.45, 0.45, 0.45], [1.0, 0.0, 0.0])):
        arena.position = np.array([[distance, 0.0] for distance in distances])
        arena.velocity = np.zeros((3, 2))
        arena.step(backward)
        assert arena.kinds[:, lesson].tolist() == paid


def test_the_hand_written_rule_solves_the_distance_lesson(brain):
    arena = DistanceArena(300, make_encoder(brain), 0)
    assert arena.in_view.all() and 0.5 < (arena.distance < NEAR_M).mean() < 0.8
    assert measure(arena, arena.decisions, lambda _: arena.rule())["success"] > 0.9


def test_hunt_practice_starts_more_often_around_the_border(brain):
    encoder = make_encoder(brain)
    hunt, practice = HuntArena(1000, encoder, 0), HuntPracticeArena(1000, encoder, 0)
    assert (hunt.distance < 0.8).sum() == 0
    assert 0.3 < (practice.distance < 0.8).mean() < 0.6


def test_a_silent_neuron_still_responds_a_little():
    potential = torch.tensor([-3.0, -0.1, 0.5])
    rate = torch.tanh(potential.clamp(min=0))
    deep, shallow, active = _slope(potential, rate)
    assert 0 < deep < shallow < 0.3
    assert active == 1 - rate[2] ** 2


def test_the_steady_copy_follows_slowly_and_leaves_the_learner_alone():
    learning = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.zeros_(learning.weight)
    steady = SteadyCopy(learning, rate=0.25)
    torch.nn.init.ones_(learning.weight)
    steady.follow()
    steady.follow()
    assert torch.allclose(steady.network.weight, torch.tensor(1 - 0.75 ** 2))
    assert (learning.weight == 1).all()


def test_the_gru_baseline_is_as_large_as_the_brain_and_changes_when_it_learns(brain):
    learner = PPOGRU(brain)
    size, budget = (sum(part.numel() for part in net.parameters()) for net in (learner.policy, brain))
    assert 0.9 * budget < size <= budget
    before = [part.detach().clone() for part in learner.policy.parameters()]
    untouched = brain.synapses.strength.detach().clone()
    learner.update(TurnArena(4, make_encoder(brain), 0), 6)
    assert any((old != new).any() for old, new in zip(before, learner.policy.parameters()))
    assert torch.equal(untouched, brain.synapses.strength)


def test_the_gru_itself_chooses_the_commands_it_learns_from(brain):
    learner, arena, chosen = PPOGRU(brain), TurnArena(8, make_encoder(brain), 0), []
    with torch.no_grad():
        learner.policy.command.bias[COMMANDS.index("backward")] = 50.0
    play = arena.step
    arena.step = lambda command: (chosen.append(command.copy()), play(command))[1]
    learner.update(arena, 5)
    assert (np.stack(chosen) == COMMANDS.index("backward")).all()


def test_the_gru_acts_step_by_step_as_it_is_replayed(brain):
    learner = PPOGRU(brain)
    drives = [torch.rand(3, 5, 2, brain.input_size(name)) for name in ("motion_input", "detail_input", "leg_input")]
    whole, _ = learner._run(*drives)
    act, state, steps = gru_act(learner.policy), None, []
    for step in range(5):
        logits, state = act([drive[:, step] for drive in drives], state)
        steps.append(logits)
    torch.testing.assert_close(torch.stack(steps, 1), whole)


def test_eprop_is_our_message_without_any_link_between_neurons():
    from experiments.brain_rl import EProp

    brain = make_brain(build_connectivity(512), 1)
    ours, control = TraceRL(brain), EProp(brain)
    control.feedback = torch.zeros_like(control.feedback)
    control.feedback[..., ours.readout.region] = ours.readout.weights
    steps = ours.message_steps + 1
    slopes = [torch.rand(3, 2, brain.half_size) for _ in range(steps)]
    rates = [torch.rand(3, 2, brain.half_size) for _ in range(steps + 1)]
    chosen, silent = torch.randn(3, 5), torch.zeros(brain.half_size, 2 * brain.half_size)
    for mine, other in zip(ours.message(chosen, slopes, rates, silent),
                           control.message(chosen, slopes, rates, silent)):
        torch.testing.assert_close(mine, other)


@pytest.mark.parametrize("kind", ["speed", "stall"])
def test_practice_turns_at_different_speeds_and_the_legs_feel_it(brain, monkeypatch, kind):
    plain = LostPreyPracticeArena(400, make_encoder(brain), 3)
    monkeypatch.setenv("PACE", kind)
    arena = LostPreyPracticeArena(400, make_encoder(brain), 3)
    np.testing.assert_array_equal(arena.position, plain.position)
    left, felt = np.full(400, COMMANDS.index("turn_left")), []
    for _ in range(arena.decisions):
        arena.step(left)
        felt.append(arena._turned / math.radians(23.5))
    felt = np.array(felt)
    stuck = felt == 0
    pace = np.median(felt, axis=0)  # every step also varies by 10%
    assert 0.58 < pace.min() < 0.75 and 1.1 < pace.max() < 1.3
    assert stuck.any() == (kind == "stall")
    if kind == "stall":
        assert 0.4 < stuck.any(0).mean() < 0.6
        assert set(stuck.sum(0)) <= {0, 3, 4, 5, 6, 7, 8}
    scoring = LostPreyArena(5, make_encoder(brain), 3)
    assert scoring._pace() == 1.0


def test_turning_compass_keeps_pointing_at_the_hidden_prey(monkeypatch):
    from core.connectivity import arcuate_columns, turning_cells
    from training.policy import as_drive, hold

    monkeypatch.setenv("COMPASS", "turn")
    wiring = build_connectivity(512)
    brain = make_brain(wiring, 1)
    region = brain.regions["arcuate_body"]
    holds = torch.tensor(turning_cells(region.stop - region.start) == 0)
    bearing = (torch.tensor(arcuate_columns(len(holds))) + 0.5) * math.tau / 16
    bearing = torch.stack((bearing, -bearing))[:, holds]
    arena, state = LostPreyArena(200, make_encoder(brain), 5), None
    seen = arena.observe()
    for _ in range(arena.decisions):
        with torch.no_grad():
            rates, state = brain(*map(hold, as_drive(seen)), state)
        hill = rates[:, -1][..., region][..., holds]
        pointed = torch.atan2((hill * bearing.sin()).sum((1, 2)), (hill * bearing.cos()).sum((1, 2)))
        off = (pointed.numpy() - arena.bearing + math.pi) % math.tau - math.pi
        seen, _ = arena.step(arena.rule())
    assert np.mean(np.abs(off) < math.radians(20)) > 0.95
    # The same connections as before; only signs and starting strengths differ.
    monkeypatch.delenv("COMPASS")
    old = build_connectivity(512)
    np.testing.assert_array_equal(old.source, wiring.source)
    np.testing.assert_array_equal(old.target, wiring.target)


def test_practice_can_ask_for_a_closer_stop_than_scoring(brain, monkeypatch):
    monkeypatch.setenv("AIM", "7")
    monkeypatch.setenv("AWAY", "1")
    stop, left = (np.full(3, COMMANDS.index(name)) for name in ("stop", "turn_left"))
    for kind, stopping, turning in ((LostPreyPracticeArena, [1, 0, 0], [0, 1, 1]),
                                    (LostPreyArena, [1, 1, 0], [0, 0, 1])):
        for command, paid in ((stop, stopping), (left, turning)):
            arena = kind(3, make_encoder(brain), 0)
            place(arena, np.radians([4, 12, 40]))
            arena._bearing_before = arena.bearing
            np.testing.assert_array_equal(arena._reward(command, arena.distance), paid)
        assert arena.succeeding.tolist() == [True, True, False]


def test_practice_can_start_threats_farther_away(brain, monkeypatch):
    from training.arena import AvoidArena, AvoidPracticeArena

    encoder = make_encoder(brain)
    scored = AvoidArena(400, encoder, 0)
    plain = AvoidPracticeArena(400, encoder, 0)
    monkeypatch.setenv("ROOM", "far")
    far = AvoidPracticeArena(400, encoder, 0)
    np.testing.assert_array_equal(plain.threat, far.threat)
    np.testing.assert_array_equal(plain.position[~far.threat], far.position[~far.threat])
    np.testing.assert_allclose(plain.bearing, far.bearing)
    beyond = far.distance > 0.95
    assert not beyond[~far.threat].any() and 0.35 < beyond[far.threat].mean() < 0.55
    assert far.distance.max() <= 1.3 and scored.distance.max() <= 0.95


def test_a_gru_with_the_compass_acts_as_it_is_replayed_and_leaves_the_compass_alone(monkeypatch):
    for name, value in (("QUIET", "on"), ("COMPASS", "fixed"), ("GRU_COMPASS", "on")):
        monkeypatch.setenv(name, value)
    brain = make_brain(build_connectivity(512), 1)
    learner = PPOGRU(brain)
    learner.update(TurnArena(4, make_encoder(brain), 0), 6)
    for inborn, now in zip(brain.parameters(), learner.policy.compass.parameters()):
        assert torch.equal(inborn, now)
    drives = [torch.rand(3, 5, 2, brain.input_size(name))
              for name in ("motion_input", "detail_input", "leg_input")]
    whole, _ = learner._run(*learner.prepare(*drives))
    act, state, steps = gru_act(learner.policy), None, []
    for step in range(5):
        logits, state = act([drive[:, step] for drive in drives], state)
        steps.append(logits)
    torch.testing.assert_close(torch.stack(steps, 1), whole)


def test_neglected_commands_are_tried_and_nothing_changes_without_the_switch(monkeypatch):
    from training import trace_rl

    chances = torch.tensor([[0.97, 0.02, 0.01, 0.0, 0.0]])
    monkeypatch.setattr(trace_rl, "_TRY", 0.0)
    assert trace_rl.try_neglected(chances) is chances
    monkeypatch.setattr(trace_rl, "_TRY", 0.02)
    lifted = trace_rl.try_neglected(chances)
    assert lifted.min() > 0.018 and lifted.argmax() == 0
    torch.testing.assert_close(lifted.sum(-1), torch.ones(1))
