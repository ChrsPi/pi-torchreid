"""PCB: one classifier for each horizontal strip of the feature map."""

from collections import OrderedDict

from torch import Tensor, nn
from torch.nn import functional

from pi_torchreid._init import init_weights
from pi_torchreid.registry import HEADS
from pi_torchreid.types import BackboneOutput, FeatureInfo, ReIDOutput

__all__ = ["PCBHead"]


@HEADS.register("pcb")
class PCBHead(nn.Module):
    """Part-based Convolutional Baseline, over the patches of any backbone.

    The classic model is the ``resnet50`` backbone with ``last_stride=1`` and this head
    with 4 or 6 parts. Logits are ``part_0``, the top strip, to ``part_{parts - 1}``.

    The embedding is ``parts * patch_dim`` wide: 12,288 for the classic 6 parts.

    Reference: Sun et al. Beyond Part Models: Person Retrieval with Refined Part Pooling
    (and A Strong Convolutional Baseline). ECCV 2018.
    """

    def __init__(self, info: FeatureInfo, num_classes: int, parts: int = 6, reduced_dim: int = 256) -> None:
        super().__init__()
        if parts < 1:
            raise ValueError(f"PCB needs at least one part, got {parts}")
        self.parts = parts
        self.dropout = nn.Dropout(0.5)
        # Named as in torchreid checkpoints: conv5.layers.0 and conv5.layers.1.
        reduce = nn.Sequential(
            nn.Conv2d(info.patch_dim, reduced_dim, 1, bias=False), nn.BatchNorm2d(reduced_dim), nn.ReLU(inplace=True)
        )
        self.conv5 = nn.Sequential(OrderedDict(layers=reduce))
        self.classifier = nn.ModuleList(nn.Linear(reduced_dim, num_classes) for _ in range(parts))
        init_weights(self)

    def forward(self, features: BackboneOutput) -> ReIDOutput:
        strips = self._strips(features)
        reduced = self.conv5(strips)
        logits = {f"part_{i}": classifier(reduced[:, :, i, 0]) for i, classifier in enumerate(self.classifier)}
        # Computed last, as in torchreid, so that gradients are summed in the same order.
        embedding = self._join(strips)
        return ReIDOutput(embedding, logits, {"global": embedding})

    def embed(self, features: BackboneOutput) -> Tensor:
        return self._join(self._strips(features))

    def _strips(self, features: BackboneOutput) -> Tensor:
        # In training, dropout applies to the metric feature too, as in torchreid.
        return self.dropout(functional.adaptive_avg_pool2d(features.patches, (self.parts, 1)))

    def _join(self, strips: Tensor) -> Tensor:
        return functional.normalize(strips, dim=1).flatten(1)
