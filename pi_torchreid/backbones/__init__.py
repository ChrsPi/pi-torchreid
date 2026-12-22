"""Backbones: images to :class:`~pi_torchreid.types.BackboneOutput`.

Each module registers its backbones in ``BACKBONES`` when imported here. To add one,
extend :class:`Backbone`, whose docstring states the contract.

Importing this package must stay cheap, so ``timm`` is only imported when a timm backbone
is built.
"""

from pi_torchreid.backbones import osnet, resnet, timm
from pi_torchreid.backbones.base import Backbone, weight_decay_groups

__all__ = ["Backbone", "weight_decay_groups"]
