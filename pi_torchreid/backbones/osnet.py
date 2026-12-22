"""OSNet, OSNet-IBN and OSNet-AIN.

Contract, for the implementation that replaces this stub:

- One registered name per torchreid architecture, listed in ``VARIANTS``. None takes
  options beyond ``input_size`` and ``pretrained``.
- ``state_dict`` keys and shapes equal those of the old model without ``classifier.*``,
  so that old weights load by name. The 512-wide ``fc`` layer belongs to the backbone.
- ``patches`` is the output of ``conv5``; ``pooled`` is that map averaged, then ``fc``;
  ``cls`` is ``None``. ``pooled`` equals the old eval-mode output exactly.
- The native size is 256x128, with ImageNet mean and std and bilinear resizing.
- ``pretrained=True`` loads the ImageNet weights that the old model downloads, using
  weights-only loading. A tensor that does not match is an error, except the classifier.
- Layers initialise as in the old model.
"""

from functools import partial

from pi_torchreid.backbones.base import Backbone
from pi_torchreid.registry import BACKBONES

VARIANTS = (
    "osnet_x1_0",
    "osnet_x0_75",
    "osnet_x0_5",
    "osnet_x0_25",
    "osnet_ibn_x1_0",
    "osnet_ain_x1_0",
    "osnet_ain_x0_75",
    "osnet_ain_x0_5",
    "osnet_ain_x0_25",
)


class OSNet(Backbone):
    def __init__(self, variant: str, input_size: tuple[int, int] | None, pretrained: bool) -> None:
        super().__init__()
        raise NotImplementedError(f"{variant} is not implemented yet")


for _variant in VARIANTS:
    BACKBONES.register(_variant)(partial(OSNet, _variant))
