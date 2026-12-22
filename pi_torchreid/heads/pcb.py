"""PCB: one classifier for each horizontal strip of the feature map.

Contract, for the implementation that replaces this stub:

- With the ``resnet50`` backbone at ``last_stride=1``, outputs equal those of the old
  ``pcb_p4`` and ``pcb_p6`` in both modes. In train mode the old model's dropout also
  affects the embedding, so it does here.
- ``logits`` has ``part_0`` to ``part_{parts - 1}``, from top to bottom.
- ``embedding`` is every strip's pooled patches, each normalised, joined in the old
  model's element order. ``metric_features["global"]`` is the same tensor.
- ``state_dict`` keys are ``conv5.layers.*`` and ``classifier.<part>.*``, as in the old
  model, and initialisation matches it.
"""

from torch import nn

from pi_torchreid.registry import HEADS
from pi_torchreid.types import FeatureInfo


@HEADS.register("pcb")
class PCBHead(nn.Module):
    def __init__(self, info: FeatureInfo, num_classes: int, parts: int = 6, reduced_dim: int = 256) -> None:
        super().__init__()
        raise NotImplementedError("The pcb head is not implemented yet")
