"""The optimiser and the learning rate of each weight."""

from collections import Counter
import inspect

import torch

from pi_torchreid.backbones.base import weight_decay_groups
from pi_torchreid.config import OptimConfig
from pi_torchreid.model import ReIDModel
from pi_torchreid.registry import construct

__all__ = ["build_optimizer"]


def build_optimizer(model: ReIDModel, config: OptimConfig) -> torch.optim.Optimizer:
    """Builds the ``torch.optim`` class ``config.name`` for all weights of a model.

    The backbone's groups come first, from ``backbone.param_groups`` with ``backbone_lr``
    and ``layer_decay``. If ``backbone_lr`` is not set, it is ``lr`` times
    ``backbone.relative_lr``: the same for CNNs, and a tenth for ViTs. The head's follow, from
    :func:`~pi_torchreid.backbones.base.weight_decay_groups` with ``lr``. Every group has two
    keys that PyTorch ignores: ``part``, which is ``"backbone"`` or ``"head"``, and
    ``initial_lr``, the rate that :func:`pi_torchreid.schedule.set_learning_rates` scales.

    Weights that are frozen now are included, because they may be unfrozen later. PyTorch
    does not touch a weight without a gradient, so weight decay does not change them.

    A ``backbone_lr`` of 0 keeps the backbone's weights as they are, but its batch-norm
    statistics still follow the images, and its gradients are still calculated. To avoid
    both, set ``train.freeze_backbone_epochs`` to the length of the run.

    ``config.options`` go to the constructor, checked with
    :func:`pi_torchreid.registry.construct`. ``RAdam`` gets ``decoupled_weight_decay=True``
    unless they say otherwise. ``Adam`` and ``AdamW`` use PyTorch's fused implementation
    unless they choose one. Move the model to its device first.

    Raises:
        ValueError: if ``torch.optim`` has no such optimiser, or its step needs a closure,
            as that of ``LBFGS`` does; or if the backbone's groups lack a weight or a rate.
    """
    factory = _find(config.name)
    options = config.options
    if factory is torch.optim.RAdam:
        options.setdefault("decoupled_weight_decay", True)  # as the authors' own code does
    if factory in (torch.optim.Adam, torch.optim.AdamW) and not options.keys() & {"foreach", "fused", "differentiable"}:
        # Half the time of PyTorch's default for large models, and no temporary memory. Not
        # for SGD: it gains little, and fails if a weight gets its first gradient late.
        options["fused"] = True
    if config.weight_decay:  # some optimisers have none, which must be an error only if it is wanted
        options["weight_decay"] = config.weight_decay

    backbone_lr = config.lr * model.backbone.relative_lr if config.backbone_lr is None else config.backbone_lr
    parts = {
        "backbone": model.backbone.param_groups(backbone_lr, config.weight_decay, config.layer_decay),
        "head": weight_decay_groups(model.head, config.lr, config.weight_decay),
    }
    groups = []
    for part, part_groups in parts.items():
        for group in part_groups:
            if "lr" not in group:
                raise ValueError(
                    f"A group from {type(model.backbone).__name__}.param_groups has no 'lr'. "
                    "PyTorch ignores other keys, such as timm's 'lr_scale'"
                )
            groups.append({"weight_decay": config.weight_decay, **group, "part": part, "initial_lr": group["lr"]})
    optimizer = construct("optimiser", config.name, factory, groups, lr=config.lr, **options)
    _check_complete(model, optimizer)
    return optimizer


def _find(name: str) -> type[torch.optim.Optimizer]:
    base = torch.optim.Optimizer
    classes = {
        key: value
        for key, value in vars(torch.optim).items()
        if isinstance(value, type) and issubclass(value, base) and value is not base
    }
    usable = [key for key, value in classes.items() if not _needs_closure(value)]
    if name not in usable:
        reason = "needs a closure, which training does not have" if name in classes else "is not an optimiser"
        raise ValueError(f"torch.optim.{name} {reason}. Available: {', '.join(sorted(usable))}")
    return classes[name]


def _needs_closure(optimizer: type[torch.optim.Optimizer]) -> bool:
    return inspect.signature(optimizer.step).parameters["closure"].default is inspect.Parameter.empty


def _check_complete(model: ReIDModel, optimizer: torch.optim.Optimizer) -> None:
    counts = Counter(id(parameter) for group in optimizer.param_groups for parameter in group["params"])
    wrong = [name for name, parameter in model.named_parameters() if counts[id(parameter)] != 1]
    if wrong:
        raise ValueError(
            "Every weight must be in exactly one group of the optimiser, which is not so for "
            f"{', '.join(wrong)}. Check {type(model.backbone).__name__}.param_groups"
        )
