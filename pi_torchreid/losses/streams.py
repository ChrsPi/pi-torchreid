"""Applying one loss to several streams of a :class:`~pi_torchreid.types.ReIDOutput`."""

from collections.abc import Callable, Mapping
from fnmatch import fnmatchcase

from torch import Tensor

__all__ = ["over_streams"]


def over_streams(
    loss: Callable[[Tensor], Tensor], streams: Mapping[str, Tensor], weights: Mapping[str, float] | None = None
) -> Tensor:
    """Applies ``loss`` to each stream and joins the results into one scalar.

    Without ``weights`` that is their average. With it, each key is a pattern for stream
    names, such as ``"part_*"``, in which only ``*``, ``?`` and ``[...]`` are special and
    case matters. The streams of a pattern are averaged and multiplied by its weight, and
    the patterns are added up. A stream that fits two patterns counts in both, and one that
    fits none is not used.

    Losses of other packages can use it too:

    .. code-block:: python

        def forward(self, output, batch):
            return over_streams(lambda x: my_loss(x, batch.pids), output.metric_features, self.streams)

    Raises:
        ValueError: if there are no streams, ``weights`` is empty, or a pattern fits no
            stream. The message lists the streams there are.
    """
    if not streams:
        raise ValueError("The model returns no streams for this loss: use another head or loss")
    if weights is None:
        weights = {"*": 1.0}
    names = ", ".join(streams)
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(
            f"streams must give each pattern a weight, as in {{'part_*': 0.5}}, got {weights!r}. Available: {names}"
        )

    matches = {pattern: [name for name in streams if fnmatchcase(name, pattern)] for pattern in weights}
    for pattern, matched in matches.items():
        if not matched:
            raise ValueError(f"No stream fits {pattern!r}. Available: {names}")
    # Once per stream, also if several patterns use it.
    values = {name: loss(streams[name]) for name in dict.fromkeys(sum(matches.values(), []))}
    return sum(
        weights[pattern] * sum(values[name] for name in matched) / len(matched) for pattern, matched in matches.items()
    )
