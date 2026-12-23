"""Scores from a distance matrix.

This module imports nothing else from ``evaluation``, because datasets import it.

A right match's place is one more than the number of images that are ranked before it. So
nothing is sorted except the few right matches: each wrong image is only counted, which is
much faster than sorting the gallery and needs far less memory. The work is done for some
queries at a time and takes a few hundred MB, whatever the size of the matrix.

**Equal distances** count against the model: wrong images are ranked before right ones. The
result then does not depend on the order of the gallery, and a model that gives every image
the same embedding gets the worst possible scores, not those of a lucky order.
"""

from collections.abc import Iterator

import torch
from torch import Tensor

from pi_torchreid.types import EmbeddingSet

__all__ = ["cmc_and_map", "single_shot_cmc_and_map"]

_RANKS = (1, 5, 10, 20)
_BLOCK = 2**22  # distances handled at once


def cmc_and_map(
    distances: Tensor, query: EmbeddingSet, gallery: EmbeddingSet, *, ignore_same_camera: bool = True
) -> dict[str, float]:
    """The usual ReID scores, as defined for Market-1501.

    Only the labels of ``query`` and ``gallery`` are used. A query is left out of the
    averages if none of the gallery images it may match shows its individual. Of equal
    distances, those of wrong images are ranked first.

    Args:
        distances: ``[len(query), len(gallery)]``, smaller is more alike.
        ignore_same_camera: for each query, skip gallery images with both its pid and its
            camid.

    Returns:
        ``mAP``, then ``rank1``, ``rank5``, ``rank10`` and ``rank20``, each the share of queries
        with a right match among that many first results. Ranks above the size of the gallery
        are left out. Last is ``mINP``, which looks at the right match that is hardest to
        find: the number of right matches divided by the place of the last one, averaged
        over queries. All are from 0 to 1.

    Raises:
        ValueError: if the sizes do not agree, a distance is not a number, or no query is
            left.
    """
    _check_sizes(distances, query, gallery)
    precision, first, last = [], [], []
    for block, right, wrong, _ in _blocks(distances, query, gallery, ignore_same_camera):
        found = right.any(1)
        block, right, wrong = block[found], right[found], wrong[found]
        if not len(block):
            continue
        # The distances of the right matches of each query, sorted, then filled up with inf.
        counts = right.sum(1)
        real = torch.arange(int(counts.max())) < counts[:, None]
        matches = torch.full(real.shape, torch.inf, dtype=block.dtype)
        matches[real] = block[right]
        matches = matches.sort(1).values
        # Count each wrong image at the first right match that is not nearer than itself.
        # Summed up, that is how many wrong images are ranked before each match.
        position = torch.searchsorted(matches, block)
        before = torch.zeros(len(block), real.shape[1] + 1, dtype=torch.int64)
        before = before.scatter_add_(1, position, wrong.long()).cumsum(1)[:, :-1]

        number = torch.arange(1, real.shape[1] + 1)
        place = before + number
        precision.append((number / place.double() * real).sum(1) / counts)
        first.append(place[:, 0])
        last.append(counts / place.gather(1, counts[:, None] - 1)[:, 0].double())
    if not precision:
        raise ValueError(_nothing_to_score(ignore_same_camera))

    first = torch.cat(first)
    return {
        "mAP": float(torch.cat(precision).mean()),
        **{f"rank{k}": float((first <= k).double().mean()) for k in _RANKS if k <= len(gallery)},
        "mINP": float(torch.cat(last).mean()),
    }


def single_shot_cmc_and_map(
    distances: Tensor, query: EmbeddingSet, gallery: EmbeddingSet, *, repeats: int = 10, seed: int = 0
) -> dict[str, float]:
    """The scores of CUHK03's classic protocol, with the same names as :func:`cmc_and_map`.

    The ranks are averages over ``repeats`` draws, for each query, of one random gallery
    image per individual, after skipping those with the query's pid and camid. ``mAP`` and
    ``mINP`` use the whole gallery. The draws depend only on ``seed``, and the global random
    states are not used.
    """
    scores = cmc_and_map(distances, query, gallery)
    generator = torch.Generator().manual_seed(seed)
    pids, sizes = gallery.pids.unique(return_counts=True)  # sorted
    by_pid = gallery.pids.argsort(stable=True)
    starts = sizes.cumsum(0) - sizes

    places = []
    for block, right, _, pid in _blocks(distances, query, gallery, ignore_same_camera=True):
        # One number per query, draw and individual. The remainder chooses the image. The
        # query's own individual is drawn separately, because some of its images are skipped.
        draws = torch.randint(2**62, (len(block), repeats, len(pids) + 1), generator=generator)
        found = right.any(1)
        block, right, pid, draws = block[found], right[found], pid[found], draws[found]
        if not len(block):
            continue
        row = torch.arange(len(block))[:, None]
        others = block[row[..., None], by_pid[starts + draws[..., :-1] % sizes]]
        counts = right.sum(1)
        matches = right.nonzero()[:, 1]
        chosen = (counts.cumsum(0) - counts)[:, None] + draws[..., -1] % counts[:, None]
        match = block[row, matches[chosen]]
        nearer = (others <= match[..., None]) & (pids != pid[:, None])[:, None]
        places.append(nearer.sum(2) + 1)
    places = torch.cat(places)
    return scores | {f"rank{k}": float((places <= k).double().mean()) for k in _RANKS if k <= len(gallery)}


def _blocks(
    distances: Tensor, query: EmbeddingSet, gallery: EmbeddingSet, ignore_same_camera: bool
) -> Iterator[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Yields, for some queries at a time, distances, right matches, wrong matches and pids."""
    for start in range(0, len(query), max(1, _BLOCK // len(gallery))):
        part = slice(start, start + max(1, _BLOCK // len(gallery)))
        block, pids = distances[part].contiguous(), query.pids[part]
        if block.isnan().any():
            raise ValueError("Some distances are not a number, so there is nothing to rank")
        right = pids[:, None] == gallery.pids
        wrong = ~right
        if ignore_same_camera:
            right &= query.camids[part, None] != gallery.camids
        yield block, right, wrong, pids


def _check_sizes(distances: Tensor, query: EmbeddingSet, gallery: EmbeddingSet) -> None:
    if distances.shape != (len(query), len(gallery)):
        raise ValueError(
            f"Distances of shape {list(distances.shape)} do not fit {len(query)} query and {len(gallery)} gallery images"
        )
    if not distances.numel():
        raise ValueError(f"Nothing to score: {len(query)} query and {len(gallery)} gallery images")


def _nothing_to_score(ignore_same_camera: bool) -> str:
    message = "No query has a right match in the gallery. Its pids must mean the same individuals as those of the query"
    if ignore_same_camera:
        message += (
            ". Images from the query's own camera were skipped; "
            "if the dataset has no camera labels, set its ignore_same_camera to False"
        )
    return message
