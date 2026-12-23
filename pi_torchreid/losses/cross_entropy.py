"""Classification loss over the logits of every classifier."""

from collections.abc import Mapping

from torch import Tensor, nn
from torch.nn import functional

from pi_torchreid.losses.streams import over_streams
from pi_torchreid.registry import LOSSES
from pi_torchreid.types import Batch, ReIDOutput

__all__ = ["CrossEntropy"]


@LOSSES.register("cross_entropy")
class CrossEntropy(nn.Module):
    """Cross-entropy between ``output.logits`` and ``batch.pids``.

    Args:
        label_smoothing: from 0 to 1, the share of the target that is spread evenly over all
            individuals.
        streams: weights, see :func:`~pi_torchreid.losses.streams.over_streams`.

    Calculated in float32, also if the logits are not.
    """

    def __init__(self, label_smoothing: float = 0.0, streams: Mapping[str, float] | None = None) -> None:
        super().__init__()
        if not 0 <= label_smoothing <= 1:
            raise ValueError(f"label_smoothing must be from 0 to 1, got {label_smoothing}")
        self.label_smoothing = label_smoothing
        self.streams = streams

    def forward(self, output: ReIDOutput, batch: Batch) -> Tensor:
        def loss(logits: Tensor) -> Tensor:
            # Converted first, because on a GPU PyTorch rounds log-probabilities to the type of the logits.
            return functional.cross_entropy(logits.float(), batch.pids, label_smoothing=self.label_smoothing)

        return over_streams(loss, output.logits, self.streams)
