"""The default head: batch norm between the metric feature and the classifier.

Contract, for the implementation that replaces this stub:

- ``metric_features["global"]`` is the pooled feature before batch norm, ``embedding`` the
  same after it, and ``logits["global"]`` a linear layer without bias over ``embedding``.
- The batch norm's bias stays at zero and is not trained.
"""

from torch import nn

from pi_torchreid.registry import HEADS
from pi_torchreid.types import FeatureInfo


@HEADS.register("bnneck")
class BNNeckHead(nn.Module):
    def __init__(self, info: FeatureInfo, num_classes: int) -> None:
        super().__init__()
        raise NotImplementedError("The bnneck head is not implemented yet")
