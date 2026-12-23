"""Which images form each training batch.

A sampler is a plain object that computes the batches of any epoch from the seed and the
epoch alone, so a resumed run sees what an uninterrupted one would. It keeps no state and
uses no global generator. Every batch is full, because batch norm and triplet loss work
badly, or not at all, on the few images that may be left at the end.
"""

from collections.abc import Sequence

import numpy as np

from pi_torchreid.config import SamplerConfig
from pi_torchreid.registry import construct
from pi_torchreid.types import Item

__all__ = ["DatasetSampler", "DomainSampler", "IdentitySampler", "RandomSampler", "Sampler", "build_sampler"]


class Sampler:
    """The base class. ``items`` are the training images, whose positions make up batches.

    Raises:
        ValueError: in the constructor, if the images or the batch size do not allow a
            single batch, saying what to change.
    """

    def __init__(self, items: Sequence[Item], batch_size: int, seed: int) -> None:
        self.items = items
        self.batch_size = batch_size
        self.seed = seed

    def batches(self, epoch: int) -> list[list[int]]:
        """Returns the batches of one epoch, counted from 0, as positions in ``items``.

        The number of batches is at least 1 and may differ a little between epochs. The
        order within a batch means nothing.
        """
        raise NotImplementedError

    def _generator(self, epoch: int) -> np.random.Generator:
        return np.random.default_rng((self.seed % 2**64, epoch))  # NumPy accepts no negative seed


class RandomSampler(Sampler):
    """Every image once per epoch, in random order. An incomplete last batch is dropped."""

    def __init__(self, items: Sequence[Item], batch_size: int, seed: int) -> None:
        super().__init__(items, batch_size, seed)
        if len(items) < batch_size:
            raise ValueError(f"batch_size={batch_size} is more than the {len(items)} training images. Lower it")

    def batches(self, epoch: int) -> list[list[int]]:
        order = self._generator(epoch).permutation(len(self.items))
        full = len(order) - len(order) % self.batch_size
        return order[:full].reshape(-1, self.batch_size).tolist()


class IdentitySampler(Sampler):
    """``batch_size / images_per_id`` random individuals, with ``images_per_id`` images each.

    Triplet loss needs this. In an epoch, each individual's images are shuffled and dealt
    out in groups. One with fewer than ``images_per_id`` images gets one group, with
    repeats; otherwise images left over after the last full group wait for another epoch. The
    epoch ends when too few individuals have groups left to fill a batch with different ones.

    ``batch_size`` must be a multiple of ``images_per_id``, and at least twice as large.
    """

    def __init__(self, items: Sequence[Item], batch_size: int, seed: int, images_per_id: int = 4) -> None:
        super().__init__(items, batch_size, seed)
        _check_divides(batch_size, "images_per_id", images_per_id)
        self.images_per_id = images_per_id
        self.ids_per_batch = batch_size // images_per_id
        if self.ids_per_batch < 2:
            raise ValueError(
                f"batch_size={batch_size} must be at least twice images_per_id={images_per_id}, "
                "so that a batch has different individuals"
            )
        self._images = _Groups([pid for _, pid, _, _ in items])
        ids = len(self._images.sizes)
        if ids < self.ids_per_batch:
            raise ValueError(
                f"batch_size={batch_size} with images_per_id={images_per_id} needs {self.ids_per_batch} individuals, "
                f"but there are {ids}. Lower batch_size or raise images_per_id"
            )

    def batches(self, epoch: int) -> list[list[int]]:
        generator = self._generator(epoch)
        size = self.images_per_id
        images = self._images.shuffled(generator)
        for group in np.flatnonzero(self._images.sizes < size):
            images[group] = generator.choice(images[group], size).tolist()

        dealt = [0] * len(images)  # images used so far, of each individual
        available = list(range(len(images)))
        batches = []
        while len(available) >= self.ids_per_batch:
            batch = []
            # From the last place to the first, so that the swaps below leave the other places alone.
            for place in sorted(generator.choice(len(available), self.ids_per_batch, replace=False).tolist())[::-1]:
                pid = available[place]
                start = dealt[pid]
                batch += images[pid][start : start + size]
                dealt[pid] = start + size
                if start + 2 * size > len(images[pid]):
                    available[place] = available[-1]
                    available.pop()
            batches.append(batch)
        return batches


class _SourceSampler(Sampler):
    """Batches from a fixed number of random sources, with equally many images each."""

    def __init__(
        self, items: Sequence[Item], batch_size: int, seed: int, labels: Sequence[int], kind: str, per_batch: int
    ) -> None:
        super().__init__(items, batch_size, seed)
        option = f"{kind}s_per_batch"
        _check_divides(batch_size, option, per_batch)
        self.sources_per_batch = per_batch
        self.images_per_source = batch_size // per_batch
        self._images = _Groups(labels)
        if len(self._images.sizes) < per_batch:
            raise ValueError(f"{option}={per_batch}, but the training data has only {len(self._images.sizes)}")
        smallest = int(self._images.sizes.argmin())
        if self._images.sizes[smallest] < self.images_per_source:
            raise ValueError(
                f"batch_size={batch_size} with {option}={per_batch} takes {self.images_per_source} images from a "
                f"{kind}, but {kind} {self._images.labels[smallest]} has only {self._images.sizes[smallest]}. "
                f"Lower batch_size or raise {option}"
            )

    def batches(self, epoch: int) -> list[list[int]]:
        generator = self._generator(epoch)
        size = self.images_per_source
        images = self._images.shuffled(generator)
        used = [0] * len(images)
        batches = []
        while all(len(group) - start >= size for group, start in zip(images, used, strict=True)):
            batch = []
            for source in generator.choice(len(images), self.sources_per_batch, replace=False).tolist():
                batch += images[source][used[source] : used[source] + size]
                used[source] += size
            batches.append(batch)
        return batches


class DomainSampler(_SourceSampler):
    """``cameras_per_batch`` random cameras, with equally many images each.

    No image is used twice in an epoch, which ends when a chosen camera has too few left for
    another batch. ``batch_size`` must be a multiple of ``cameras_per_batch``.
    """

    def __init__(self, items: Sequence[Item], batch_size: int, seed: int, cameras_per_batch: int) -> None:
        super().__init__(items, batch_size, seed, [item[2] for item in items], "camera", cameras_per_batch)


class DatasetSampler(_SourceSampler):
    """Like :class:`DomainSampler`, with ``datasets_per_batch`` values of ``dsetid``."""

    def __init__(self, items: Sequence[Item], batch_size: int, seed: int, datasets_per_batch: int) -> None:
        super().__init__(items, batch_size, seed, [item[3] for item in items], "dataset", datasets_per_batch)


def build_sampler(config: SamplerConfig, items: Sequence[Item], batch_size: int, seed: int) -> Sampler:
    """Builds ``data.sampler``. Its options are checked with :func:`pi_torchreid.registry.construct`."""
    classes = {"identity": IdentitySampler, "random": RandomSampler, "domain": DomainSampler, "dataset": DatasetSampler}
    return construct("sampler", config.name, classes[config.name], items, batch_size, seed, **config.options)


class _Groups:
    """The positions of the images that share a label."""

    def __init__(self, labels: Sequence[int]) -> None:
        self.labels, self._group, self.sizes = np.unique(
            np.asarray(labels, dtype=np.int64), return_inverse=True, return_counts=True
        )

    def shuffled(self, generator: np.random.Generator) -> list[list[int]]:
        """Returns the positions of each label, in the order of ``labels``, each in random order."""
        # Sorting a shuffled list by label shuffles all groups at once.
        order = generator.permutation(len(self._group))
        order = order[np.argsort(self._group[order], kind="stable")].tolist()
        ends = np.cumsum(self.sizes).tolist()
        return [order[end - size : end] for end, size in zip(ends, self.sizes.tolist(), strict=True)]


def _check_divides(batch_size: int, option: str, value: int) -> None:
    if not isinstance(value, int) or value < 1 or batch_size % value:
        raise ValueError(f"{option} must be a whole number that divides batch_size={batch_size}, got {value}")
