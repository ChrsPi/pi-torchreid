"""What backbones, heads, losses and trainers pass to each other."""

from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import TypeAlias

import torch
from torch import Tensor

__all__ = ["BackboneOutput", "Batch", "DistanceFunction", "EmbeddingSet", "FeatureInfo", "Item", "ReIDOutput"]

# One image: path, pid (whose), camid (which camera) and dsetid (which source dataset).
Item: TypeAlias = tuple[str, int, int, int]


@dataclass
class BackboneOutput:
    """What every backbone returns.

    ``P`` and ``C`` often differ: OSNet x0_25 has 128-channel patches and a 512-wide
    pooled feature.
    """

    pooled: Tensor  #: [B, P], the backbone's own pooling
    patches: Tensor  #: [B, C, H, W], always a spatial map, CNN or ViT
    cls: Tensor | None = None  #: [B, C], None if there is no class token
    extras: dict[str, Tensor] = field(default_factory=dict)  #: e.g. an earlier layer


@dataclass
class FeatureInfo:
    """What a head needs to know about its backbone to build its layers."""

    pooled_dim: int  #: P
    patch_dim: int  #: C
    grid: tuple[int, int]  #: H, W
    has_cls: bool


@dataclass
class ReIDOutput:
    """What every head, and so every model, returns in both train and eval mode."""

    embedding: Tensor  #: [B, D], compare images with this; not normalised by the library
    logits: dict[str, Tensor]  #: stream name -> [B, num_ids]
    metric_features: dict[str, Tensor]  #: stream name -> features for triplet-style losses
    extras: dict[str, Tensor] = field(default_factory=dict)  #: for a matching custom loss


@dataclass
class Batch:
    """Images and their labels.

    Loaders make batches of ``uint8`` images, and :func:`pi_torchreid.loading.to_device`
    normalises them on the device. Losses therefore get exactly what the model got.
    """

    images: Tensor  #: [B, 3, H, W], uint8 or normalised float32
    pids: Tensor  #: [B] int64; in training, from 0 to num_classes - 1
    camids: Tensor  #: [B] int64
    dsetids: Tensor  #: [B] int64
    paths: list[str]

    def to(self, device: torch.device | str) -> "Batch":
        """Copies the tensors, without waiting for the copy if they are in pinned memory."""
        return self._map(lambda tensor: tensor.to(device, non_blocking=True))

    def pin_memory(self) -> "Batch":
        """Called by PyTorch's data loader, which would otherwise leave a custom type unpinned."""
        return self._map(Tensor.pin_memory)

    def _map(self, function: Callable[[Tensor], Tensor]) -> "Batch":
        tensors = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "paths"}
        return replace(self, **{name: function(tensor) for name, tensor in tensors.items()})


@dataclass
class EmbeddingSet:
    """The embeddings and labels of some images, all on the CPU.

    This is what :meth:`pi_torchreid.Dataset.evaluate` gets for its query and gallery
    lists, in the order of those lists. ``images[select]`` gives a subset, where ``select``
    is a slice, a boolean mask or a list of positions, as in ``query[query.dsetids == 2]``.
    """

    embeddings: Tensor  #: [N, D] float32, not normalised
    pids: Tensor  #: [N] int64
    camids: Tensor  #: [N] int64
    dsetids: Tensor  #: [N] int64

    def __post_init__(self) -> None:
        shapes = [tuple(getattr(self, f.name).shape) for f in fields(self)]
        if len(shapes[0]) != 2 or any(shape != shapes[0][:1] for shape in shapes[1:]):
            raise ValueError(f"Expected [N, D] embeddings and three [N] labels, got {', '.join(map(str, shapes))}")

    def __len__(self) -> int:
        return len(self.pids)

    def __getitem__(self, select: slice | Tensor | list[int]) -> "EmbeddingSet":
        if isinstance(select, int):  # also ends a loop over the set, which would never do what was meant
            raise TypeError("Select images with a slice, a mask or a list of positions, not one number")
        return EmbeddingSet(*(getattr(self, f.name)[select] for f in fields(self)))


# distance(query, gallery) compares every query with every gallery image, and returns a
# float32 [len(query), len(gallery)] matrix on the CPU, in which smaller means more alike.
DistanceFunction: TypeAlias = Callable[[EmbeddingSet, EmbeddingSet], Tensor]
