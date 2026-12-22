"""The head of the original OSNet and ResNet models.

Contract, for the implementation that replaces this stub:

- ``embedding`` and ``metric_features["global"]`` are the pooled feature, and
  ``logits["global"]`` is a linear layer over it.
- ``state_dict`` keys are ``classifier.weight`` and ``classifier.bias``, as in the old
  models, and initialisation matches theirs.
"""

from torch import nn

from pi_torchreid.registry import HEADS
from pi_torchreid.types import FeatureInfo


@HEADS.register("linear")
class LinearHead(nn.Module):
    def __init__(self, info: FeatureInfo, num_classes: int) -> None:
        super().__init__()
        raise NotImplementedError("The linear head is not implemented yet")
