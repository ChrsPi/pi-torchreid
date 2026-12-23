"""Pictures of the first results of each query."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import Tensor

from pi_torchreid.types import Item

__all__ = ["save_ranked_images"]

_BORDER = 5
_GAP = 10  # between results; the query stands further apart
_QUERY_GAP = 50


def save_ranked_images(
    folder: str | Path,
    distances: Tensor,
    query: Sequence[Item],
    gallery: Sequence[Item],
    *,
    top: int = 10,
    size: tuple[int, int] = (256, 128),
    ignore_same_camera: bool = True,
) -> None:
    """Writes one JPEG per query: the query, then its ``top`` nearest gallery images.

    Right matches have a green border and wrong ones a red one. The files are numbered by
    query and named after its image, as in ``00012_0002_c1s1.jpg``, so that equal names from
    different folders do not overwrite each other. ``folder`` is created if needed. As in
    scoring, wrong images come before right ones at the same distance.

    Args:
        distances: ``[len(query), len(gallery)]``, smaller is more alike.
        query: ``dataset.query``, or the part of it that ``distances`` is about.
        gallery: likewise.
        size: height and width of each image.
        ignore_same_camera: skip gallery images with the query's pid and camid.
    """
    if distances.shape != (len(query), len(gallery)):
        raise ValueError(
            f"Distances of shape {list(distances.shape)} do not fit {len(query)} query and {len(gallery)} gallery images"
        )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    height, width = size
    pids, camids = (torch.tensor([item[i] for item in gallery], dtype=torch.int64) for i in (1, 2))

    for number, (path, pid, camid, _) in enumerate(query):
        right = pids == pid
        order = torch.from_numpy(np.lexsort((right, distances[number])))
        if ignore_same_camera:
            order = order[~(right & (camids == camid))[order]]

        picture = Image.new("RGB", (width + _QUERY_GAP + top * (width + _GAP) - _GAP, height), "white")
        picture.paste(_framed(path, size, "black"), (0, 0))
        for place, i in enumerate(order[:top].tolist()):
            colour = "lime" if right[i] else "red"
            left = width + _QUERY_GAP + place * (width + _GAP)
            picture.paste(_framed(gallery[i][0], size, colour), (left, 0))
        picture.save(folder / f"{number:05d}_{Path(path).stem}.jpg", quality=90)


def _framed(path: str, size: tuple[int, int], colour: str) -> Image.Image:
    """Reads an image and draws a border inside its edges."""
    height, width = size
    with Image.open(path) as image:
        image = image.convert("RGB").resize((width - 2 * _BORDER, height - 2 * _BORDER), Image.Resampling.BICUBIC)
    return ImageOps.expand(image, _BORDER, colour)
