import numpy as np
import pytest
import torch

from core.connectivity import ACTIONS, LINKS, build_connectivity, region_counts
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
            for name in ("motion_input", "detail_input")]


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
    assert not np.any(control.source == control.target)
    pairs = np.stack((control.target, control.source), axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs)
    found = set(zip(_region_of(control, control.source), _region_of(control, control.target)))
    assert ("detail_input", "descending") in found


@pytest.mark.parametrize("shuffle", [False, True])
def test_mirrored_input_gives_mirrored_output(shuffle):
    wiring = build_connectivity()
    net = BrainNetwork(wiring.shuffled(1) if shuffle else wiring)
    motion, detail = _drive(net)
    rates, _ = net(motion, detail)
    mirrored, _ = net(motion.flip(2), detail.flip(2))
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
    motion, detail = _drive(net, batch=2, steps=12)
    whole, _ = net(motion, detail)
    first, potential = net(motion[:, :5], detail[:, :5])
    second, _ = net(motion[:, 5:], detail[:, 5:], potential)
    torch.testing.assert_close(torch.cat((first, second), dim=1), whole)


def test_fast_path_reaches_descending_neurons_before_a_choice_can():
    net = BrainNetwork()
    motion, detail = _drive(net, steps=4)
    descending = net(motion, detail)[0][0, ..., net.regions["descending"]].amax((1, 2))
    # Input, mushroom body, descending: the third step. Any choice needs a fourth.
    assert torch.all(descending[:2] == 0)
    assert descending[2] > 0


def test_activity_decays_without_connections():
    net = BrainNetwork()
    with torch.no_grad():
        net.synapses.strength.zero_()
    potential = torch.ones(1, 2, net.half_size)
    zero = [torch.zeros(1, 10, 2, net.input_size(name)) for name in ("motion_input", "detail_input")]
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
    motion, detail = _drive(net)
    with pytest.raises(ValueError):
        net(motion[..., :-1], detail)
    with pytest.raises(ValueError):
        net(motion[:, :-1], detail)
