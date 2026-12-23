"""Triplet loss with the hardest positive and negative of each batch."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional

from pi_torchreid.losses.streams import over_streams
from pi_torchreid.registry import LOSSES
from pi_torchreid.types import Batch, ReIDOutput

__all__ = ["Triplet"]


@LOSSES.register("triplet")
class Triplet(nn.Module):
    """Pushes the nearest other individual further away than the furthest image of the same.

    For each image, ``max(0, furthest positive - nearest negative + margin)``, averaged over
    the batch. Distances are Euclidean, between ``output.metric_features`` as they are.

    An image that is alone with its pid is its own positive, at distance 0. It still pushes
    others away, but pulls nothing closer. The identity sampler gives every image a positive.

    Args:
        margin: at least 0, or ``None`` for the soft margin of the paper, which has nothing to
            tune: ``log(1 + exp(furthest positive - nearest negative))``.
        streams: weights, see :func:`~pi_torchreid.losses.streams.over_streams`.

    Distances are calculated in float32, also under autocast, where squared lengths would
    overflow or lose precision. The gradient is finite where two features are equal.

    A batch that shows only one individual has no negatives. The first batch is checked, as a
    wrong sampler or batch size shows there. Looking into every batch would make the GPU wait,
    which costs about 4% of a ResNet-50 training step, so the loss of a later one is NaN. The
    trainer stops at that.

    Raises:
        ValueError: in ``forward``, if all images of the first batch show one individual. The
            message suggests the identity sampler.

    Reference: Hermans et al. In Defense of the Triplet Loss for Person Re-Identification.
    arXiv 2017.
    """

    def __init__(self, margin: float | None = 0.3, streams: Mapping[str, float] | None = None) -> None:
        super().__init__()
        if margin is not None and margin < 0:
            raise ValueError(f"margin must be at least 0, or null for a soft margin, got {margin}")
        self.margin = margin
        self.streams = streams
        self._checked = False

    def forward(self, output: ReIDOutput, batch: Batch) -> Tensor:
        same = batch.pids == batch.pids[:, None]
        if not self._checked and same.all():
            raise ValueError(
                f"The triplet loss needs at least two individuals in a batch, but all {len(batch.pids)} images show "
                "one. Use the identity sampler, and a batch_size of at least twice its images_per_id"
            )
        self._checked = True
        with torch.autocast(batch.pids.device.type, enabled=False):
            return over_streams(
                lambda features: self._loss(features.float(), same), output.metric_features, self.streams
            )

    def _loss(self, features: Tensor, same: Tensor) -> Tensor:
        products = features @ features.t()
        lengths = (
            products.diagonal()
        )  # squared; taken from the same matrix, so that images are exactly 0 from themselves
        distances = lengths + lengths[:, None] - 2 * products
        # Rounding can make a square negative, and the gradient of a root is infinite at 0.
        # Below the minimum the gradient is 0.
        distances = distances.clamp(min=1e-12).sqrt()

        furthest_positive = distances.masked_fill(~same, 0).amax(1)
        nearest_negative = distances.masked_fill(same, torch.inf).amin(1).masked_fill(same.all(1), torch.nan)
        difference = furthest_positive - nearest_negative
        if self.margin is None:
            return functional.softplus(difference).mean()
        return (difference + self.margin).clamp(min=0).mean()
