"""The head of the original OSNet and ResNet models."""

from torch import Tensor, nn

from pi_torchreid._init import init_weights
from pi_torchreid.registry import HEADS
from pi_torchreid.types import BackboneOutput, FeatureInfo, ReIDOutput

__all__ = ["LinearHead"]


@HEADS.register("linear")
class LinearHead(nn.Module):
    """One classifier over the pooled feature, which is also the embedding."""

    def __init__(self, info: FeatureInfo, num_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(info.pooled_dim, num_classes)
        init_weights(self)

    def forward(self, features: BackboneOutput) -> ReIDOutput:
        pooled = features.pooled
        return ReIDOutput(pooled, {"global": self.classifier(pooled)}, {"global": pooled})

    def embed(self, features: BackboneOutput) -> Tensor:
        return features.pooled
