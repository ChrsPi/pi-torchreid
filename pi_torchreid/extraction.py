"""Embedding a folder of images into a file that NumPy can read."""

from collections.abc import Iterator
import logging
import os
from pathlib import Path
from typing import Literal

import numpy as np

from pi_torchreid.evaluation import embed_images
from pi_torchreid.model import ReIDModel, check_precision
from pi_torchreid.writing import replace_file

__all__ = ["IMAGE_SUFFIXES", "extract"]

IMAGE_SUFFIXES = (".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp")

logger = logging.getLogger(__name__)


def extract(
    model: ReIDModel,
    folder: str | Path,
    out: str | Path,
    *,
    metric: Literal["cosine", "euclidean"],
    batch_size: int = 100,
    workers: int = 8,
    precision: Literal["fp32", "bf16", "fp16"] = "fp32",
) -> int:
    """Embeds every image in ``folder`` and its subfolders, on the model's device.

    Writes an ``.npz`` file that ``numpy.load`` reads without pickle:

    - ``embeddings``: ``[N, D]`` float32, not normalised.
    - ``paths``: ``[N]`` text, the image of each row, relative to ``folder`` and with ``/``
      on every system. Rows are sorted by it.
    - ``metric``: text, how embeddings should be compared: ``cosine`` or ``euclidean``.

    An image is a file whose name ends in one of ``IMAGE_SUFFIXES``, in any case. Hidden files
    and folders are left out. Links are followed, except back to a folder that they are in.
    ``out`` is replaced once the new file is complete; after an error it is as it was.

    Args:
        metric: ``header.metric`` of the file the model was loaded from.
        batch_size, workers, precision: see :func:`~pi_torchreid.evaluation.embed_images`.

    Returns:
        The number of images.

    Raises:
        FileNotFoundError: if there is no image.
        OSError: if an image or subfolder cannot be read, or ``out`` cannot be written.
        ValueError: if ``out`` does not end in ``.npz``, which also protects a model given by
            mistake; if an embedding is not finite, or the device cannot calculate in
            ``precision``.
    """
    folder, out = Path(folder), Path(out)
    check_precision(precision, next(model.parameters()).device)
    if out.is_dir():  # found now, not after embedding everything
        raise IsADirectoryError(f"{out} is a folder. Give the name of a file, such as {out / 'features.npz'}")
    if out.suffix != ".npz":
        raise ValueError(f"The new file must end in .npz, got {str(out)!r}")
    paths = sorted(path.relative_to(folder).as_posix() for path in _images(folder))
    if not paths:
        raise FileNotFoundError(f"There are no images in {folder}. Their names end in {', '.join(IMAGE_SUFFIXES)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(out.parent, os.W_OK):
        raise PermissionError(f"Cannot write to the folder {out.parent}")

    logger.info("Embedding %d images of %s in %s", len(paths), folder, precision)
    items = [(str(folder / path), 0, 0, 0) for path in paths]
    images = embed_images(model, items, batch_size=batch_size, workers=workers, precision=precision)
    arrays = {"embeddings": images.embeddings.numpy(), "paths": np.array(paths), "metric": np.array(metric)}

    def write(file: Path) -> None:
        with open(file, "wb") as stream:  # given the name, NumPy would add .npz to the target of a link
            np.savez(stream, **arrays)

    replace_file(out, write)
    logger.info(
        "Wrote %d embeddings of %d numbers to %s. Compare them by %s distance", *arrays["embeddings"].shape, out, metric
    )
    return len(paths)


def _images(folder: Path, inside: frozenset[str] = frozenset()) -> Iterator[Path]:
    """Finds the images. ``inside`` are the real paths of the folders that ``folder`` is in."""
    real = os.path.realpath(folder)
    if real in inside:  # a link that leads back, and would do so again and again
        return
    for entry in os.scandir(folder):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            yield from _images(folder / entry.name, inside | {real})
        elif entry.name.lower().endswith(IMAGE_SUFFIXES):
            yield folder / entry.name
