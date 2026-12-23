"""How embeddings are compared."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor
from torch.nn import functional

from pi_torchreid.evaluation.reranking import check_memory
from pi_torchreid.evaluation.reranking import rerank as apply_reranking
from pi_torchreid.types import DistanceFunction, EmbeddingSet

__all__ = ["distance_function"]

# Images compared at once, on each side. Wide embeddings are also limited by their size, so
# that a GPU needs about 1 GB at most.
_BLOCK_IMAGES = 8192
_BLOCK_BYTES = 2**28


def distance_function(
    metric: str, *, rerank: bool = False, device: torch.device | str | None = None
) -> DistanceFunction:
    """Returns the function that is given to :meth:`pi_torchreid.Dataset.evaluate`.

    Args:
        metric: ``"cosine"`` is 1 minus the cosine similarity. ``"euclidean"`` is the
            squared distance, which ranks the same as the distance itself.
        rerank: apply :func:`~pi_torchreid.evaluation.reranking.rerank` with its default
            parameters to the images of each call. This compares all of them with each other,
            see there for the memory it needs.
        device: where to calculate, by default on the CPU. The work is done in blocks, so
            that neither the embeddings nor the matrix have to fit in a GPU's memory.
            Re-ranking itself always runs on the CPU.

    The returned ``distance(query, gallery)`` takes two :class:`~pi_torchreid.EmbeddingSet`,
    or subsets of them, and returns a float32 ``[len(query), len(gallery)]`` matrix on the
    CPU. No distance is below 0. It raises ``ValueError`` if either is empty or their widths
    differ.
    """
    if metric not in ("cosine", "euclidean"):
        raise ValueError(f"Unknown metric {metric!r}. Use 'cosine' or 'euclidean'")
    device = torch.device(device or "cpu")

    def distance(query: EmbeddingSet, gallery: EmbeddingSet) -> Tensor:
        a, b = query.embeddings, gallery.embeddings
        if not len(a) or not len(b):
            raise ValueError(f"Cannot compare {len(a)} query with {len(b)} gallery images")
        if a.shape[1] != b.shape[1]:
            raise ValueError(f"Query embeddings have {a.shape[1]} numbers, and gallery embeddings {b.shape[1]}")
        if not rerank:
            return _compare(a, b, metric, device)
        check_memory(len(a) + len(b))
        return apply_reranking(*(_compare(x, y, metric, device) for x, y in ((a, b), (a, a), (b, b))))

    return distance


@torch.no_grad()
def _compare(query: Tensor, gallery: Tensor, metric: str, device: torch.device) -> Tensor:
    result = torch.empty(len(query), len(gallery))
    size = max(1, min(_BLOCK_IMAGES, _BLOCK_BYTES // (4 * query.shape[1])))
    with _full_precision(device):
        for i in range(0, len(query), size):
            a = _prepare(query[i : i + size], metric, device)
            for j in range(0, len(gallery), size):
                b = _prepare(gallery[j : j + size], metric, device)
                if metric == "cosine":
                    block = 1 - a @ b.T
                else:
                    block = a.square().sum(1)[:, None] + b.square().sum(1)
                    block.addmm_(a, b.T, alpha=-2)
                # Rounding can put equal images slightly below 0.
                result[i : i + size, j : j + size] = block.clamp_(min=0)
    return result


@contextmanager
def _full_precision(device: torch.device) -> Iterator[None]:
    """Turns off autocast and TF32 matrix products on the GPU, whose rounding would change the ranking.

    Training scripts often turn on TF32 for the whole process, to be faster.
    """
    matmul = torch.backends.cuda.matmul
    # Newer versions of PyTorch raise an error if the old setting is used after the new one.
    name, value = ("fp32_precision", "ieee") if hasattr(matmul, "fp32_precision") else ("allow_tf32", False)
    before = getattr(matmul, name)
    setattr(matmul, name, value)
    try:
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        setattr(matmul, name, before)


def _prepare(embeddings: Tensor, metric: str, device: torch.device) -> Tensor:
    embeddings = embeddings.to(device, torch.float32)
    return functional.normalize(embeddings) if metric == "cosine" else embeddings
