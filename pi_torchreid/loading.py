"""Reading images in worker processes.

A worker opens an image with PIL, resizes it with :meth:`~pi_torchreid.Preprocess.resize` and transforms
it. All of this is ``uint8``: a batch is four times smaller than normalised images would be,
and the device normalises it far faster. An image that cannot be read is an error that names
its path.

What a loader yields does not depend on the number of workers, and using one does not
change the global random states. PyTorch's ``DataLoader`` draws a number from the global
generator for each iteration unless it is given a generator of its own.
"""

from collections.abc import Iterable, Sequence
from dataclasses import replace
import os
import sys
from typing import Any
import weakref

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from pi_torchreid.preprocess import Preprocess
from pi_torchreid.samplers import Sampler
from pi_torchreid.transforms import TransformPipeline
from pi_torchreid.types import Batch, Item

__all__ = ["TrainingLoader", "evaluation_loader", "read_image", "to_device"]

# What a worker is asked for: the epoch, the position in it of the first image, and the
# images. A worker needs nothing else to be told, so it can live as long as the training.
_Request = tuple[int, int, Sequence[int]]


class TrainingLoader:
    """Yields the batches that a sampler chose, one epoch at a time.

    Workers stay alive between epochs, because starting them again takes time. The image
    at ``position`` in the epoch (batch number times batch size, plus its place in the
    batch) is transformed with the seed ``(seed, epoch, position)``.

    Args:
        workers: 0 reads in the main process, while training waits.
        pin_memory: put batches in memory that a GPU can copy from while the CPU goes on.
    """

    def __init__(
        self,
        items: Sequence[Item],
        sampler: Sampler,
        preprocess: Preprocess,
        transforms: TransformPipeline,
        *,
        workers: int,
        seed: int,
        pin_memory: bool = False,
    ) -> None:
        self._sampler = sampler
        self._requests: list[_Request] = []  # of the current epoch; the loader reads them when it starts
        self._loader = _data_loader(
            _BatchReader(items, preprocess, transforms, seed), self._requests, workers, pin_memory, keep_workers=True
        )
        # If the loader is part of a reference cycle, Python would take PyTorch's queues apart
        # before its iterator can tell the workers to stop, and then waits 5 seconds for each.
        # This keeps the iterator out of the cycle: it goes after this object, on its own.
        weakref.finalize(self, _let_go, self._loader).atexit = False

    def epoch(self, epoch: int) -> DataLoader[Batch]:
        """Returns the batches of one epoch, counted from 0, as an iterable with a length.

        Batches hold ``uint8`` images on the CPU. Use the result before asking for another
        epoch.
        """
        self._requests.clear()
        position = 0
        for batch in self._sampler.batches(epoch):
            self._requests.append((epoch, position, batch))
            position += len(batch)
        return self._loader


def evaluation_loader(
    items: Sequence[Item],
    preprocess: Preprocess,
    transforms: TransformPipeline | None = None,
    *,
    batch_size: int,
    workers: int,
    seed: int,
    pin_memory: bool = False,
) -> DataLoader[Batch]:
    """Returns an iterable over all images once, in order; the last batch may be smaller.

    Batches hold ``uint8`` images on the CPU, with the labels of the items as they are. The
    image at ``position`` is transformed with the seed ``(seed, 0, position)``.
    """
    starts = range(0, len(items), batch_size)
    requests = [(0, start, range(start, min(start + batch_size, len(items)))) for start in starts]
    reader = _BatchReader(items, preprocess, transforms or TransformPipeline([], preprocess.size), seed)
    # More workers than batches would start for nothing.
    return _data_loader(reader, requests, min(workers, len(requests)), pin_memory, keep_workers=False)


def to_device(batch: Batch, device: torch.device, preprocess: Preprocess) -> Batch:
    """Moves a batch from a loader to a device and normalises its images there."""
    batch = batch.to(device)
    return replace(batch, images=preprocess.normalize(batch.images))


class _BatchReader(Dataset):
    """Reads a whole batch for each request, in a worker or in the main process."""

    def __init__(self, items: Sequence[Item], preprocess: Preprocess, transforms: TransformPipeline, seed: int) -> None:
        self.items = items
        self.preprocess = preprocess
        self.transforms = transforms
        self.seed = seed

    def __getitem__(self, request: _Request) -> Batch:
        epoch, first, indices = request
        items = [self.items[index] for index in indices]
        images = [
            self.transforms(self.preprocess.resize(read_image(path)), (self.seed, epoch, position))
            for position, (path, _, _, _) in enumerate(items, start=first)
        ]
        paths, *labels = zip(*items, strict=True)
        # In a worker, default_collate writes into memory that is shared with the main process.
        return Batch(default_collate(images), *(torch.tensor(label) for label in labels), list(paths))


def _let_go(loader: DataLoader[Batch]) -> None:
    """Does nothing: that it is called means that the reference to ``loader`` is gone."""


def read_image(path: str | os.PathLike[str]) -> Image.Image:
    """Reads a whole image. Whatever is wrong with the file, the error is an ``OSError`` that names it."""
    try:
        with Image.open(path) as image:
            image.load()  # opening reads only the header
            return image
    except Exception as error:  # a damaged file can raise almost anything
        raise OSError(f"Cannot read the image {path}: {type(error).__name__}: {error}") from error


def _data_loader(
    reader: _BatchReader, requests: Iterable[_Request], workers: int, pin_memory: bool, *, keep_workers: bool
) -> DataLoader[Batch]:
    return DataLoader(
        reader,
        batch_size=None,  # one request is one batch already
        sampler=requests,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=keep_workers and workers > 0,
        generator=torch.Generator(),  # otherwise each iteration draws from the global one
        worker_init_fn=_ignore_lost_connections,
    )


def _ignore_lost_connections(_worker: int) -> None:
    """Keeps a worker quiet if the main process stops, as after Ctrl-C, while it receives a batch.

    Python's multiprocessing would show the lost connection as an error, with a traceback.
    """
    show = sys.excepthook

    def show_others(kind: type[BaseException], error: BaseException, trace: Any) -> None:
        if not issubclass(kind, (EOFError, ConnectionError)):
            show(kind, error, trace)

    sys.excepthook = show_others
