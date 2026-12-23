"""Learning rates from the first step of a run to the last."""

import copy

import pytest
import torch

from pi_torchreid.config import TrainConfig
from pi_torchreid.schedule import learning_rate_factor, set_learning_rates


def train_config(epochs, warmup_epochs=0, milestones=None, gamma=0.1):
    schedule = {"name": "step", "milestones": milestones, "gamma": gamma} if milestones else {}
    return TrainConfig(epochs=epochs, warmup_epochs=warmup_epochs, schedule=schedule)


def factors(config, epochs):
    return [learning_rate_factor(config, epoch) for epoch in epochs]


def test_warmup_then_cosine():
    config = train_config(epochs=10, warmup_epochs=2)
    expected = {0: 0.01, 0.5: 0.2575, 1: 0.505, 2: 1, 4: 0.8535534, 6: 0.5, 8: 0.1464466, 10: 0}
    assert factors(config, expected) == pytest.approx(list(expected.values()), abs=1e-7)


def test_warmup_then_steps():
    config = train_config(epochs=10, warmup_epochs=2, milestones=[4, 6], gamma=0.5)
    expected = {0: 0.01, 1: 0.505, 2: 1, 3.99: 1, 4: 0.5, 5.99: 0.5, 6: 0.25, 9.99: 0.25}
    assert factors(config, expected) == pytest.approx(list(expected.values()))


def test_a_milestone_during_warmup_counts_from_then_on():
    config = train_config(epochs=10, warmup_epochs=4, milestones=[2])
    expected = {1.99: 0.01 + 0.99 * 1.99 / 4, 2: 0.1 * 0.505, 4: 0.1, 9: 0.1}
    assert factors(config, expected) == pytest.approx(list(expected.values()))


@pytest.mark.parametrize("milestones", [None, [100]])
@pytest.mark.parametrize("epochs", [1, 3, 5])
def test_a_run_that_ends_in_the_warmup_only_warms_up(epochs, milestones):
    config = train_config(epochs, warmup_epochs=5, milestones=milestones)
    steps = [step / 10 for step in range(10 * epochs)]
    assert factors(config, steps) == pytest.approx([0.01 + 0.99 * epoch / 5 for epoch in steps])


def test_one_epoch_without_warmup():
    assert factors(train_config(epochs=1), [0, 0.5, 1]) == pytest.approx([1, 0.5, 0])


def test_all_groups_are_scaled_together_from_their_own_rates():
    weights = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
    rates = [0.1, 0.01, 0.0]
    optimizer = torch.optim.SGD(
        [{"params": [w], "lr": rate, "initial_lr": rate} for w, rate in zip(weights, rates, strict=True)]
    )
    config = train_config(epochs=10, warmup_epochs=2)
    for epoch in (1, 0, 2):  # from the initial rate each time, not the last one
        set_learning_rates(optimizer, config, epoch)
        factor = learning_rate_factor(config, epoch)
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([rate * factor for rate in rates])


def test_a_backbone_that_was_frozen_gets_a_warmup_of_its_own():
    weights = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    parts = zip(("backbone", "head"), weights, strict=True)
    optimizer = torch.optim.SGD([{"params": [w], "lr": 1.0, "initial_lr": 1.0, "part": part} for part, w in parts])
    config = train_config(epochs=10, warmup_epochs=2, milestones=[8])
    config.freeze_backbone_epochs = 4

    expected = {0: (0, 0.01), 1: (0, 0.505), 3.99: (0, 1), 4: (0.01, 1), 5: (0.505, 1), 6: (1, 1), 8: (0.1, 0.1)}
    for epoch, rates in expected.items():
        set_learning_rates(optimizer, config, epoch)
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(rates)


@pytest.mark.parametrize("milestones", [None, [2, 3]])
def test_a_resumed_run_has_exactly_the_same_rates(milestones):
    config = train_config(epochs=5, warmup_epochs=1, milestones=milestones)
    steps_per_epoch = 7

    def run(optimizer, start, stop):
        rates = []
        for step in range(start * steps_per_epoch, stop * steps_per_epoch):
            set_learning_rates(optimizer, config, step / steps_per_epoch)
            rates.append(optimizer.param_groups[0]["lr"])
        return rates

    def new_optimizer(lr):
        return torch.optim.SGD([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr, "initial_lr": lr}])

    whole = run(new_optimizer(0.3), 0, 5)
    first = new_optimizer(0.3)
    assert run(first, 0, 2) == whole[: 2 * steps_per_epoch]
    second = new_optimizer(1.0)  # the rate comes from the saved state
    second.load_state_dict(copy.deepcopy(first.state_dict()))
    assert run(second, 2, 5) == whole[2 * steps_per_epoch :]


@pytest.mark.filterwarnings("ignore:Detected call of `lr_scheduler.step")
@pytest.mark.parametrize("epochs", [1, 10, 250])
def test_equals_pytorch_at_whole_epochs(epochs):
    """The old code used these two schedulers, once per epoch."""
    milestones = [150, 3, 7, 7]  # in any order, and one twice
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    steps = torch.optim.lr_scheduler.MultiStepLR(
        torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0), milestones, gamma=0.3
    )
    for epoch in range(epochs):
        assert learning_rate_factor(train_config(epochs), epoch) == pytest.approx(cosine.get_last_lr()[0], abs=1e-12)
        for part in (0, 0.5, 0.999):  # constant between milestones
            factor = learning_rate_factor(train_config(epochs, milestones=milestones, gamma=0.3), epoch + part)
            assert factor == pytest.approx(steps.get_last_lr()[0], rel=1e-12)
        cosine.step()
        steps.step()
