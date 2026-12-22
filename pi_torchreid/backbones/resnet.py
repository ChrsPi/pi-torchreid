"""ResNet-50, plain and with IBN-a or IBN-b.

Contract, for the implementation that replaces this stub:

- One registered name, ``resnet50``. The old architectures are option sets:

  ================== ===========================================
  torchreid name     options
  ================== ===========================================
  resnet50           none
  resnet50_fc512     ``last_stride=1, fc_dim=512``
  resnet50_ibn_a     ``ibn="a"``
  resnet50_ibn_b     ``ibn="b"``
  pcb_p4, pcb_p6     ``last_stride=1``, plus the ``pcb`` head
  ================== ===========================================

- ``state_dict`` keys and shapes equal those of the old model without its head
  (``classifier.*``, and PCB's ``conv5.*``), so that old weights load by name. The
  ``fc`` layer of ``fc_dim`` belongs to the backbone.
- ``patches`` is the output of ``layer4``; ``pooled`` is that map averaged, then ``fc``
  if there is one; ``cls`` is ``None``. ``pooled`` equals the old eval-mode output exactly.
- The native size is 256x128, with ImageNet mean and std and bilinear resizing.
- ``pretrained=True`` loads the same ImageNet tensors as the old model, using weights-only
  loading. Any mismatch is an error other than the ones expected: the ImageNet classifier,
  our own ``fc``, the batch counters the file lacks, and the layers that IBN changes.
- Layers initialise as in the old model.
"""

from typing import Literal

from pi_torchreid.backbones.base import Backbone
from pi_torchreid.registry import BACKBONES


@BACKBONES.register("resnet50")
class ResNet50(Backbone):
    def __init__(
        self,
        input_size: tuple[int, int] | None,
        pretrained: bool,
        ibn: Literal["a", "b"] | None = None,
        last_stride: int = 2,
        fc_dim: int | None = None,
    ) -> None:
        super().__init__()
        raise NotImplementedError("resnet50 is not implemented yet")
