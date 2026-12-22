"""Any supported timm model as a backbone.

``import timm`` means the installed package here, not this file, because imports are
absolute. It is slow to import, so do it inside functions; a test checks this.

Contract, for the implementation that replaces this stub:

- One registered name, ``timm``. ``model`` is the timm name, with its weights tag. Other
  options go to ``timm.create_model``, and one the model does not accept is an error.
- ``pooled`` is timm's own pooled feature without a classifier. ``patches`` is always a
  map, with every prefix token removed; ``cls`` is set only if the model has a class
  token, not for register tokens.
- ``preprocess`` takes mean, std and interpolation from the model's timm configuration.
  ``source`` is where timm finds the weights and ``licence`` what it records for them.
- An unsupported layout (Swin, Hiera, NaFlex) and a size that is not a multiple of the
  patch size are errors when the backbone is built.
- ``param_groups`` supports ``layer_decay``, with timm's ``lr_scale`` multiplied into
  ``lr``, and spares the same parameters from weight decay as the base class.
"""

from typing import Any

from pi_torchreid.backbones.base import Backbone
from pi_torchreid.registry import BACKBONES


@BACKBONES.register("timm")
class TimmBackbone(Backbone):
    def __init__(self, input_size: tuple[int, int] | None, pretrained: bool, model: str, **options: Any) -> None:
        super().__init__()
        raise NotImplementedError("The timm adapter is not implemented yet")
