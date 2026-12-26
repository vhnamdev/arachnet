import numpy as np
import pytest
import torch

from core.connectivity import (
    ACTIONS, INPUT_REGIONS, LINKS, arcuate_columns, build_connectivity, learning_share,
    region_counts, turning_cells,
)
from core.network import BrainNetwork
from core.synapse import MirroredSynapses


def _region_of(wiring, index):
    names = np.empty(wiring.half_size, dtype=object)
    for name, region in wiring.regions.items():
        names[region] = name
    return names[index % wiring.half_size]


def _drive(net, *, batch=1, steps=10, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.rand(batch, steps, 2, net.input_size(name), generator=generator)
            for name in INPUT_REGIONS]


@pytest.mark.parametrize("size", [256, 512, 1024, 5090, 50_900])
def test_size_is_exact_and_keeps_columns_and_action_groups(size):
    counts = region_counts(size)
    assert sum(counts.values()) == size
    assert min(counts.values()) > 0
    assert counts["arcuate_body"] % 32 == 0
    assert counts["action_selection"] % 8 == 0


def test_only_the_drawn_links_exist():
    wiring = build_connectivity()
    crosses = wiring.source >= wiring.half_size
    found = set(zip(_region_of(wiring, wiring.source), _region_of(wiring, wiring.target)))
    assert found == {(link.source, link.target) for link in LINKS}
    allowed = {(link.source, link.target) for link in LINKS if link.crosses_midline}
    crossing = set(zip(_region_of(wiring, wiring.source[crosses]),
                       _region_of(wiring, wiring.target[crosses])))
    assert crossing == allowed
    assert not np.any(wiring.source == wiring.target)


def test_sparse_wiring_keeps_every_link_and_limits_inputs():
    wiring = build_connectivity(1024, inputs_per_neuron=40)
    found = set(zip(_region_of(wiring, wiring.source), _region_of(wiring, wiring.target)))
    assert found == {(link.source, link.target) for link in LINKS}
    assert np.bincount(wiring.target).max() <= 40
    pairs = np.stack((wiring.target, wiring.source), axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs)


def test_shuffled_control_changes_sources_only():
    wiring = build_connectivity()
    control = wiring.shuffled(3)
    np.testing.assert_array_equal(control.target, wiring.target)
    np.testing.assert_array_equal(control.sign, wiring.sign)
    np.testing.assert_array_equal(control.initial, wiring.initial)
    assert not np.any(control.source == control.target)
    pairs = np.stack((control.target, control.source), axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs)
    found = set(zip(_region_of(control, control.source), _region_of(control, control.target)))
    assert ("detail_input", "descending") in found


def test_shuffling_within_regions_keeps_the_map_but_not_the_columns():
    wiring = build_connectivity()
    control = wiring.shuffled(3, within_regions=True)
    np.testing.assert_array_equal(
        _region_of(control, control.source), _region_of(wiring, wiring.source))
    assert not np.any(control.source == control.target)
    pairs = np.stack((control.target, control.source), axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs)
    arcuate = wiring.regions["arcuate_body"]
    onto = (wiring.target >= arcuate.start) & (wiring.target < arcuate.stop)
    assert np.mean(control.source[onto] != wiring.source[onto]) > 0.8


@pytest.mark.parametrize("shuffle", [False, True])
def test_mirrored_input_gives_mirrored_output(shuffle):
    wiring = build_connectivity()
    net = BrainNetwork(wiring.shuffled(1) if shuffle else wiring)
    motion, detail, legs = _drive(net)
    rates, _ = net(motion, detail, legs)
    mirrored, _ = net(motion.flip(2), detail.flip(2), legs.flip(2))
    assert not torch.allclose(rates[:, :, 0], rates[:, :, 1])
    torch.testing.assert_close(mirrored, rates.flip(2))


def test_dense_and_sparse_storage_agree():
    wiring = build_connectivity(inputs_per_neuron=20)
    rate = torch.rand(3, 2, wiring.half_size)
    results = []
    for sparse in (False, True):
        synapses = MirroredSynapses(wiring, sparse=sparse)
        out = synapses.current(synapses.matrix(), rate)
        out.square().sum().backward()
        results.append((out.detach(), synapses.strength.grad))
    torch.testing.assert_close(results[0], results[1])


def test_run_can_continue_from_its_potential():
    net = BrainNetwork()
    motion, detail, legs = _drive(net, batch=2, steps=12)
    whole, _ = net(motion, detail, legs)
    first, potential = net(motion[:, :5], detail[:, :5], legs[:, :5])
    second, _ = net(motion[:, 5:], detail[:, 5:], legs[:, 5:], potential)
    torch.testing.assert_close(torch.cat((first, second), dim=1), whole)


def test_fast_path_works_without_arcuate_body_or_action_choice():
    net = BrainNetwork()
    index = net.synapses.index
    choice, arcuate = net.regions["action_selection"], net.regions["arcuate_body"]
    with torch.no_grad():
        for region in (choice, arcuate):
            net.synapses.strength[(index[0] >= region.start) & (index[0] < region.stop)] = 0
    motion, detail, legs = _drive(net, steps=5)
    rates = net(motion, detail, legs)[0][0]
    assert torch.all(rates[..., choice] == 0) and torch.all(rates[..., arcuate] == 0)
    descending = rates[..., net.regions["descending"]].amax((1, 2))
    # Input, small cells, output neurons, descending: the fourth step.
    assert torch.all(descending[:3] == 0)
    assert descending[3] > 0


def _column_rates(net, rates):
    """Return mean activity around the circle, from behind on the right to behind on the left."""
    region = net.regions["arcuate_body"]
    columns = torch.tensor(arcuate_columns(region.stop - region.start))
    sides = [[side[region][columns == c].mean().item() for c in range(8)] for side in rates]
    return np.array(sides[1][::-1] + sides[0])


def _column_drive(net, columns, *, steps, strength=1.0):
    """Drive motion neurons tuned to given columns of the left side, or -1 - c on the right."""
    count = net.input_size("motion_input")
    motion = torch.zeros(1, steps, 2, count)
    places = (torch.arange(count) + 0.5) * 4 / count % 1 * 8
    for column, scale in columns.items():
        side, column = (0, column) if column >= 0 else (1, -1 - column)
        motion[0, :, side, places.long() == column] = strength * scale
    return motion, *(torch.zeros(1, steps, 2, net.input_size(name)) for name in INPUT_REGIONS[1:])


def test_arcuate_body_keeps_one_direction_after_the_input_ends():
    net = BrainNetwork()
    with torch.inference_mode():
        # Column 1 on the left is stronger than column 5 on the right.
        _, potential = net(*_column_drive(net, {1: 1.0, -6: 0.6}, steps=50))
        rates, _ = net(*_column_drive(net, {}, steps=250), potential)
    # A step lasts 20 ms, so this is five seconds in the dark.
    late = _column_rates(net, rates[0, -1])
    assert abs(int(late.argmax()) - 9) <= 1
    # The mean of a column includes its turning neurons, which are nearly silent here.
    assert late.max() > 0.1 and late[:7].max() == 0


def test_arcuate_body_moves_to_a_new_direction():
    net = BrainNetwork()
    with torch.inference_mode():
        _, potential = net(*_column_drive(net, {1: 1.0}, steps=50))
        rates, _ = net(*_column_drive(net, {-6: 1.0}, steps=100), potential)
    assert _column_rates(net, rates[0, -1]).argmax() == 2


def test_only_one_layer_of_the_arcuate_body_answers_to_turning():
    kind = turning_cells(48)
    assert (kind[:24] == 0).all()
    assert [(kind[24:] == k).sum() for k in (-1, 0, 1)] == [8, 8, 8]


@pytest.mark.parametrize("shuffle", [False, True])
def test_senses_and_compass_are_inborn(shuffle):
    wiring = build_connectivity()
    share = learning_share((wiring.shuffled(1) if shuffle else wiring).regions)
    learns = {name for name, place in wiring.regions.items() if share[place].all()}
    assert learns == set(wiring.regions) - {*INPUT_REGIONS, "arcuate_body"}
    assert set(share) == {0.0, 1.0}


def test_shuffling_can_keep_the_inputs_of_one_region():
    wiring = build_connectivity()
    control = wiring.shuffled(3, keep="arcuate_body")
    region = wiring.regions["arcuate_body"]
    kept = (wiring.target >= region.start) & (wiring.target < region.stop)
    np.testing.assert_array_equal(control.source[kept], wiring.source[kept])
    np.testing.assert_array_equal(control.source[~kept], wiring.shuffled(3).source[~kept])
    assert np.mean(control.source[~kept] != wiring.source[~kept]) > 0.5


def test_activity_decays_without_connections():
    net = BrainNetwork()
    with torch.no_grad():
        net.synapses.strength.zero_()
    potential = torch.ones(1, 2, net.half_size)
    zero = [torch.zeros(1, 10, 2, net.input_size(name)) for name in INPUT_REGIONS]
    _, potential = net(*zero, potential)
    arcuate = potential[..., net.regions["arcuate_body"]]
    torch.testing.assert_close(arcuate, torch.full_like(arcuate, np.exp(-0.2 / 0.20)))


def test_training_moves_strengths_and_keeps_action_signs():
    net = BrainNetwork()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
    before = net.synapses.weight.detach().clone()
    for _ in range(5):
        optimizer.zero_grad()
        rates, _ = net(*_drive(net, batch=4))
        (net.action_rates(rates)[:, -1, 0, ACTIONS.index("wait")] - 0.8).square().mean().backward()
        optimizer.step()
    weight, sign = net.synapses.weight, net.synapses.sign
    assert not torch.allclose(weight, before)
    assert torch.all(weight[sign < 0] <= 0)
    assert torch.all(weight[sign > 0] >= 0)


def test_wrong_input_shape_is_rejected():
    net = BrainNetwork()
    motion, detail, legs = _drive(net)
    with pytest.raises(ValueError):
        net(motion[..., :-1], detail, legs)
    with pytest.raises(ValueError):
        net(motion[:, :-1], detail, legs)


def test_one_route_can_be_redrawn_alone():
    wiring = build_connectivity()
    control = wiring.shuffled(3, within_regions=True, only=("motion_input", "arcuate_body"))
    moved = control.source != wiring.source
    eyes, compass = wiring.regions["motion_input"], wiring.regions["arcuate_body"]
    assert moved.any()
    assert np.isin(wiring.source[moved] % wiring.half_size, np.r_[eyes]).all()
    assert np.isin(wiring.target[moved], np.r_[compass]).all()
