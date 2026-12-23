"""The default head: batch norm between the metric feature and the classifier."""

from torch import Tensor, nn

from pi_torchreid.registry import HEADS
from pi_torchreid.types import BackboneOutput, FeatureInfo, ReIDOutput

__all__ = ["BNNeckHead"]


@HEADS.register("bnneck")
class BNNeckHead(nn.Module):
    """Lets the triplet and classification losses each work in the space that suits them.

    Reference: Luo et al. Bag of Tricks and a Strong Baseline for Deep Person
    Re-Identification. CVPR Workshops 2019.
    """

    def __init__(self, info: FeatureInfo, num_classes: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(info.pooled_dim)
        # Without offsets, the classifier separates identities by angle around the origin,
        # which is what cosine distance compares.
        self.bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(info.pooled_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)  # the paper's reference code

    def forward(self, features: BackboneOutput) -> ReIDOutput:
        embedding = self.bn(features.pooled)
        return ReIDOutput(embedding, {"global": self.classifier(embedding)}, {"global": features.pooled})

    def embed(self, features: BackboneOutput) -> Tensor:
        return self.bn(features.pooled)
