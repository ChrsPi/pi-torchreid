"""What the models of torchreid compute, saved while its code was still part of this library.

``torchreid_models.npz`` holds for each of the fifteen models, with ``CLASSES`` identities:

- ``<arch>/names`` and ``<arch>/shapes``: every tensor of a checkpoint;
- ``<arch>/embeddings``: what the model returned in eval mode for the first two of :func:`images`;
- ``<arch>/logits``: ``[classifiers, 4, identities]`` for all four, in train mode without dropout;
- ``<arch>/statistics``: the root mean square of each running mean and variance after that step.

All of it was calculated with the weights of :func:`weights`. These and the images depend on
nothing but NumPy's ``RandomState``, whose numbers never change.
"""

from pathlib import Path
import zlib

import numpy as np
import torch
from torch import Tensor

CLASSES = 7
SIZE = (96, 48)
with np.load(Path(__file__).with_name("torchreid_models.npz")) as _file:
    REFERENCE = dict(_file)
ARCHITECTURES = sorted({key.partition("/")[0] for key in REFERENCE})


def tensors(arch: str, num_classes: int = CLASSES) -> dict[str, tuple[int, ...]]:
    """Returns the shape of every tensor in a checkpoint of torchreid."""
    shapes = {}
    for name, text in zip(REFERENCE[f"{arch}/names"].tolist(), REFERENCE[f"{arch}/shapes"].tolist(), strict=True):
        shape = tuple(map(int, text.split()))
        shapes[name] = (num_classes, *shape[1:]) if name.startswith("classifier.") else shape
    return shapes


def weights(arch: str, num_classes: int = CLASSES) -> dict[str, Tensor]:
    """Returns a checkpoint in which no two tensors are alike."""
    return {name: made_up(name, shape) for name, shape in tensors(arch, num_classes).items()}


def made_up(name: str, shape: tuple[int, ...]) -> Tensor:
    """Returns values that depend on the name and shape, of a size that keeps activations near 1."""
    if name.endswith("num_batches_tracked"):
        return torch.tensor(len(name))
    values = np.random.RandomState(zlib.crc32(name.encode())).random_sample(shape)  # from 0 to 1
    if len(shape) > 1:
        values = (2 * values - 1) * (6 / np.prod(shape[1:])) ** 0.5
    elif name.endswith(("bias", "running_mean")):
        values = 0.4 * values - 0.2
    else:
        values += 1 if name.endswith("running_var") else 0.5
    return torch.from_numpy(values.astype(np.float32))


def images() -> Tensor:
    """Returns four normalised images made of coloured squares."""
    colours = np.random.RandomState(0).uniform(-2, 2, (4, 3, SIZE[0] // 8, SIZE[1] // 8))
    return torch.from_numpy(np.kron(colours, np.ones((8, 8))).astype(np.float32))
