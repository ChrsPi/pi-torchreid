"""The base class of every backbone."""

import re
from typing import Any

from torch import Tensor, nn

from pi_torchreid.preprocess import Preprocess
from pi_torchreid.types import BackboneOutput

__all__ = ["Backbone", "weight_decay_groups"]

# Matches one part of a parameter's dotted name, such as "pos_embed" or "class_embedding".
_TOKEN_NAME = re.compile(
    r"(pos|position|positional|cls|class|reg|register|mask|dist)_(embed|embedding|embeddings|token|tokens)"
)


def weight_decay_groups(module: nn.Module, lr: float, weight_decay: float) -> list[dict[str, Any]]:
    """Returns optimiser groups that spare what weight decay would harm.

    Biases, normalisation weights, and position and class tokens get no weight decay.
    Frozen parameters are included, because they may be unfrozen during training.
    """
    decay, no_decay, seen = [], [], set()
    for module_name, child in module.named_modules():
        for name, parameter in child.named_parameters(prefix=module_name, recurse=False):
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            spared = (
                parameter.ndim <= 1  # biases, most normalisation weights and layer scales
                or name.endswith("bias")
                or isinstance(child, (nn.LayerNorm, nn.RMSNorm))  # can span several dimensions
                or any(_TOKEN_NAME.fullmatch(part) for part in name.split("."))
            )
            (no_decay if spared else decay).append(parameter)
    groups = [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]
    return [group for group in groups if group["params"]]


class Backbone(nn.Module):
    """Turns normalised images into features.

    A subclass is built as ``(input_size, pretrained, **options)``, the first two by
    position. ``input_size`` is ``(height, width)``, or ``None`` for the native size.
    With ``pretrained=False`` it must not touch the network. It must set
    ``self.preprocess``, whose ``size`` equals ``input_size`` if that was given.

    ``source`` and ``licence`` describe the published weights that ``pretrained=True``
    loads. Set them whatever ``pretrained`` is, because a model rebuilt from a checkpoint
    still derives from those weights. Leave them ``None`` if there are none.

    Feature sizes are measured, not declared; see :func:`pi_torchreid.measure_features`.
    """

    preprocess: Preprocess
    source: str | None = None  #: e.g. "timm/vit_pe_core_small_patch16_384.fb"
    licence: str | None = None  #: SPDX identifier in lower case, e.g. "apache-2.0"
    #: The model is faster on a GPU with weights in PyTorch's channels_last memory format. True
    #: only where it was measured: other backbones gain nothing, or are slower.
    channels_last: bool = False
    #: The backbone's learning rate as a share of optim.lr, unless optim.backbone_lr is set.
    relative_lr: float = 1.0

    def forward(self, images: Tensor) -> BackboneOutput:
        raise NotImplementedError

    def param_groups(self, lr: float, weight_decay: float, layer_decay: float | None = None) -> list[dict[str, Any]]:
        """Returns optimiser groups holding every parameter exactly once.

        Override this to support ``layer_decay``, the factor by which each layer's
        learning rate is smaller than that of the layer after it. Put the result in
        ``lr``: PyTorch ignores other keys, such as timm's ``lr_scale``.
        """
        if layer_decay is not None:
            raise ValueError(f"{type(self).__name__} does not support layer_decay")
        return weight_decay_groups(self, lr, weight_decay)
