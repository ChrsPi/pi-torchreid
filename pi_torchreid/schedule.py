"""Learning rates over the length of a run.

The rate is a plain function of how far the run is. There is no scheduler object, so there is
nothing to save or restore. All groups of the optimiser are scaled together, except that a
backbone that is frozen at first gets a warmup of its own when it starts to learn.
"""

import math

import torch

from pi_torchreid.config import TrainConfig

__all__ = ["learning_rate_factor", "set_learning_rates"]

_WARMUP_START = 0.01


def learning_rate_factor(config: TrainConfig, epoch: float, start: int = 0) -> float:
    """Returns what an initial learning rate is multiplied by.

    Args:
        epoch: finished epochs, with a fraction inside an epoch: from 0 at the first step to
            just under ``config.epochs`` at the last.
        start: the epoch in which these weights begin to learn. Before it, the factor is 0.

    The factor is the product of two:

    - Warmup rises in a straight line from 0.01 at ``start`` to 1 after ``warmup_epochs``
      more, and stays 1.
    - The ``cosine`` schedule is 1 until ``warmup_epochs`` and then falls along half a
      cosine, to 0 at ``epochs``. The ``step`` schedule is ``gamma`` to the power of the
      number of milestones at or before ``epoch``. Neither depends on ``start``.

    A run that ends during the warmup is allowed. Without warmup, both schedules equal
    PyTorch's ``CosineAnnealingLR`` and ``MultiStepLR`` at whole epochs.
    """
    if epoch < start:
        return 0.0
    warmup = config.warmup_epochs
    trained = epoch - start
    factor = _WARMUP_START + (1 - _WARMUP_START) * trained / warmup if trained < warmup else 1.0
    if config.schedule.name == "step":
        return factor * config.schedule.gamma ** sum(milestone <= epoch for milestone in config.schedule.milestones)
    if epoch > warmup:
        factor *= (1 + math.cos(math.pi * (epoch - warmup) / (config.epochs - warmup))) / 2
    return factor


def set_learning_rates(optimizer: torch.optim.Optimizer, config: TrainConfig, epoch: float) -> None:
    """Sets ``lr`` of every group to its ``initial_lr`` times :func:`learning_rate_factor`.

    Groups whose ``part`` is ``"backbone"`` start after ``freeze_backbone_epochs``.
    """
    for group in optimizer.param_groups:
        start = config.freeze_backbone_epochs if group.get("part") == "backbone" else 0
        group["lr"] = group["initial_lr"] * learning_rate_factor(config, epoch, start)
