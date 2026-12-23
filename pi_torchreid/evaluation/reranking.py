"""Re-ranking with k-reciprocal encoding."""

import logging
import os
from pathlib import Path, PurePosixPath

import torch
from torch import Tensor

__all__ = ["check_memory", "rerank"]

logger = logging.getLogger(__name__)

_BLOCK = 1024  # images handled at once
_SYSTEM = Path("/")  # where Linux describes itself


@torch.no_grad()
def rerank(
    query_gallery: Tensor,
    query_query: Tensor,
    gallery_gallery: Tensor,
    *,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
) -> Tensor:
    """Returns new query-to-gallery distances that also consider shared neighbours.

    All matrices are float32 on the CPU and hold the same metric; the input is not changed.
    Results equal those of torchreid's ``re_ranking`` up to rounding.

    The three matrices and the result take ``4 * images ** 2`` bytes, where ``images`` counts
    both query and gallery: 1.5 GB for the 19,000 of Market-1501, but 35 GB for the 94,000 of
    MSMT17. What is needed on top is small. :func:`check_memory` tells beforehand if it fits.

    Reference: Zhong et al. Re-ranking Person Re-identification with k-reciprocal Encoding.
    CVPR 2017.
    """
    queries, images = query_query.shape[0], query_query.shape[0] + gallery_gallery.shape[0]
    if query_gallery.shape != (queries, images - queries):
        raise ValueError(
            f"A {list(query_gallery.shape)} matrix does not fit {queries} query and {images - queries} gallery images"
        )

    # Distances are squared, and divided by the largest one of each image.
    neighbours, largest = [], []
    for start, stop in _parts(images, queries):
        if stop <= queries:
            block = torch.cat([query_query[:, start:stop].T, query_gallery[start:stop]], 1)
        else:
            part = slice(start - queries, stop - queries)
            block = torch.cat([query_gallery[:, part].T, gallery_gallery[:, part].T], 1)
        largest.append(block.amax(1))
        neighbours.append(block.topk(min(max(k1 + 1, k2), images), largest=False).indices)
    neighbours = torch.cat(neighbours)
    largest = torch.cat(largest).square().clamp_(min=torch.finfo(torch.float32).tiny)

    def pair_distances(a: Tensor, b: Tensor) -> Tensor:
        distances = torch.empty(len(a))
        for a_is_query in (True, False):
            for b_is_query in (True, False):
                here = ((a < queries) == a_is_query) & ((b < queries) == b_is_query)
                x, y = a[here], b[here]
                if a_is_query:
                    distances[here] = query_query[y, x] if b_is_query else query_gallery[x, y - queries]
                else:
                    distances[here] = (
                        query_gallery[y, x - queries] if b_is_query else gallery_gallery[y - queries, x - queries]
                    )
        return distances.square() / largest[a]

    # Each image is described by its reciprocal neighbours, with weights that add up to 1.
    # These few weights are stored as (image, neighbour, weight), sorted by image.
    encoded = []
    for rows, members in _reciprocal_neighbours(neighbours, k1):
        weights = torch.exp(-pair_distances(rows, members))
        totals = torch.zeros(images).index_add_(0, rows, weights)
        encoded.append((rows, members, weights / totals[rows]))
    rows, members, weights = (torch.cat(parts) for parts in zip(*encoded, strict=True))
    if k2 != 1:
        rows, members, weights = _average_neighbours(rows, members, weights, neighbours[:, :k2])

    # For each neighbour, the gallery images that have it too.
    in_gallery = rows >= queries
    by_member = members[in_gallery].argsort(stable=True)
    owners, owner_weights = rows[in_gallery][by_member] - queries, weights[in_gallery][by_member]
    counts = torch.bincount(members[in_gallery], minlength=images)
    starts = counts.cumsum(0) - counts

    result = torch.empty_like(query_gallery)
    ends = torch.bincount(rows, minlength=images).cumsum(0).tolist()
    for i in range(queries):
        mine = slice(ends[i - 1] if i else 0, ends[i])
        item, position = _expand(starts[members[mine]], counts[members[mine]])
        shared = torch.minimum(weights[mine][item], owner_weights[position])
        overlap = torch.zeros(images - queries).index_add_(0, owners[position], shared)
        jaccard = 1 - overlap / (2 - overlap)
        original = query_gallery[i].square() / largest[i]
        result[i] = jaccard * (1 - lambda_value) + original * lambda_value
    return result


def check_memory(images: int) -> None:
    """Raises ``MemoryError`` if re-ranking so many images needs more memory than there is.

    Without this, the system would stop the program with no explanation. A limit set for the
    program, as containers and clusters do on Linux, counts like the size of the memory.

    There is only a warning if it needs more than half of the memory, or more than other
    programs leave free now, because that can change until re-ranking starts.
    """
    needed = 4 * images**2
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):  # not known on every system
        return
    total = min([total, *_memory_limits()])
    free = min(total, _free_memory() or total)
    message = (
        f"Re-ranking {images:,} images compares each with all others, which takes {needed / 1e9:.1f} GB of memory. "
        f"This program can use {total / 1e9:.1f} GB"
    )
    if needed > total:
        raise MemoryError(f"{message}. Set eval.rerank to false, or use a smaller test set")
    if needed > free:
        logger.warning("%s, but only %.1f GB are free now. The system may stop it", message, free / 1e9)
    elif needed > total / 2:
        logger.warning("%s", message)


def _free_memory() -> int | None:
    """Returns the bytes that Linux can give to programs without swapping, None elsewhere."""
    try:
        lines = (_SYSTEM / "proc/meminfo").read_text().splitlines()
        return next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return None


def _memory_limits() -> list[int]:
    """Returns the limits in bytes of the control groups this program is in, on Linux."""
    try:
        groups = (_SYSTEM / "proc/self/cgroup").read_text().splitlines()
    except OSError:
        return []
    limits = []
    for group in groups:
        _, controllers, path = group.split(":", 2)
        if not controllers:  # version 2
            root, name = _SYSTEM / "sys/fs/cgroup", "memory.max"
        elif "memory" in controllers.split(","):  # version 1
            root, name = _SYSTEM / "sys/fs/cgroup/memory", "memory.limit_in_bytes"
        else:
            continue
        # The limits of all groups around it count too. In a container, only the root may be visible.
        folder = PurePosixPath(path.lstrip("/"))
        for part in (folder, *folder.parents):
            try:
                limits.append(int((root / part / name).read_text()))
            except (OSError, ValueError):  # no such file, or "max"
                continue
    return limits


def _parts(images: int, queries: int) -> list[tuple[int, int]]:
    """Splits all images into ranges, none of which has both query and gallery images."""
    edges = [*range(0, queries, _BLOCK), *range(queries, images, _BLOCK), images]
    return list(zip(edges, edges[1:], strict=False))


def _reciprocal_neighbours(neighbours: Tensor, k1: int) -> list[tuple[Tensor, Tensor]]:
    """Finds, for each image, the near images that also have it among their nearest.

    A neighbour adds its own reciprocal neighbours, from a list half as long, if more than
    two thirds of them are already there.
    """
    near, half = neighbours[:, : k1 + 1], neighbours[:, : round(k1 / 2) + 1]
    near_is_mutual, half_is_mutual = _is_mutual(near), _is_mutual(half)
    result = []
    for start in range(0, len(near), _BLOCK):
        own, own_ok = near[start : start + _BLOCK], near_is_mutual[start : start + _BLOCK]  # [B, K]
        more, more_ok = half[own], half_is_mutual[own] & own_ok[..., None]  # [B, K, H]
        known = ((more[..., None] == own[:, None, None]) & own_ok[:, None, None]).any(-1) & more_ok
        more_ok &= (3 * known.sum(-1) > 2 * more_ok.sum(-1))[..., None]
        # -1 marks what does not belong. Sorting puts repeated images side by side.
        found = torch.cat([own.where(own_ok, -1), more.where(more_ok, -1).flatten(1)], 1).sort(1).values
        new = found >= 0
        new[:, 1:] &= found[:, 1:] != found[:, :-1]
        result.append((new.nonzero()[:, 0] + start, found[new]))
    return result


def _is_mutual(neighbours: Tensor) -> Tensor:
    """Tells for each neighbour whether it has the image among its own."""
    images = torch.arange(len(neighbours))[:, None, None]
    parts = zip(neighbours.split(_BLOCK), images.split(_BLOCK), strict=True)
    return torch.cat([(neighbours[part] == image).any(-1) for part, image in parts])


def _average_neighbours(
    rows: Tensor, members: Tensor, weights: Tensor, neighbours: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Replaces the weights of each image by the average over its nearest images."""
    images, k = neighbours.shape
    counts = torch.bincount(rows, minlength=images)
    starts = counts.cumsum(0) - counts
    result = []
    for start in range(0, images, _BLOCK):
        nearest = neighbours[start : start + _BLOCK].flatten()
        item, position = _expand(starts[nearest], counts[nearest])
        # One number for each pair of image and member.
        pairs, pair = ((start + item // k) * images + members[position]).unique(return_inverse=True)
        sums = torch.zeros(len(pairs)).index_add_(0, pair, weights[position])
        result.append((pairs // images, pairs % images, sums / k))
    return tuple(torch.cat(parts) for parts in zip(*result, strict=True))


def _expand(starts: Tensor, counts: Tensor) -> tuple[Tensor, Tensor]:
    """Lists the positions of several ranges, and the number of the range each belongs to."""
    item = torch.arange(len(counts)).repeat_interleave(counts)
    return item, torch.arange(len(item)) - (counts.cumsum(0) - counts - starts)[item]
