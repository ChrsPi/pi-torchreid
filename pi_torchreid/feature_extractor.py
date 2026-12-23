"""Embedding images from within a program, such as the crops of a video frame."""

from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
import os
from typing import Literal, TypeAlias

import numpy as np
from PIL import Image
import torch
from torch import Tensor

from pi_torchreid.checkpoint import load_model
from pi_torchreid.evaluation.embedding import explain_not_finite
from pi_torchreid.loading import read_image
from pi_torchreid.model import ReIDModel, autocast, check_precision, pick_device, set_memory_format

__all__ = ["FeatureExtractor"]

ImageLike: TypeAlias = str | os.PathLike[str] | Image.Image | np.ndarray

_THREADS = 4  # more gain nothing, because only a part of the work can run at the same time


class FeatureExtractor:
    """Turns images into embeddings. Everything about preprocessing comes from the model.

    ::

        extractor = FeatureExtractor("model.safetensors")
        embeddings = extractor([frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes])

    Args:
        model: a ``model.safetensors``, or a model. A model is put in eval mode, and moved if
            ``device`` is given. To embed images during its training, use
            :func:`~pi_torchreid.evaluation.embed_images`.
        device: by default that of the given model. For a file, the first GPU, or else the CPU.
        precision: ``bf16`` and ``fp16`` can be faster, and shift embeddings slightly.
        batch_size: the most images that the model gets at once.

    Attributes:
        metric: how the file says embeddings should be compared, ``cosine`` or ``euclidean``.
            ``None`` if a model was given.

    Raises:
        ValueError: if ``batch_size`` is below 1, or the device cannot calculate in ``precision``.
    """

    def __init__(
        self,
        model: ReIDModel | str | os.PathLike[str],
        *,
        device: torch.device | str | None = None,
        precision: Literal["fp32", "bf16", "fp16"] = "fp32",
        batch_size: int = 128,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.metric: str | None = None
        if not isinstance(model, ReIDModel):
            model, header = load_model(model)
            self.metric = header.metric
            device = pick_device(device)
        self.model = model.to(device).eval()
        self.device = next(model.parameters()).device
        self.precision = precision
        self.batch_size = batch_size
        check_precision(precision, self.device)
        set_memory_format(self.model)
        self._dimensions: int | None = None  # of an embedding, once it is needed

    @torch.no_grad()
    def __call__(self, images: ImageLike | Iterable[ImageLike] | Tensor) -> Tensor:
        """Embeds one image or several.

        Args:
            images: one image or a list of them, which may differ in size and kind. An image is
                a path, a PIL image, or a ``uint8 [H, W, 3]`` array in the order red, green,
                blue. OpenCV has blue first: give it ``image[..., ::-1]``.

                Or a ``uint8 [B, 3, H, W]`` tensor on any device: a batch of RGB images with
                values from 0 to 255 that already have the size ``model.preprocess.size``. They
                are normalised here.

        Returns:
            ``[N, D]`` float32 on the CPU, not normalised, with one row per image, in order. ``N``
            is 1 for a single image and 0 for an empty list.

        Raises:
            OSError: if a file cannot be read.
            TypeError, ValueError: if something is not an image as described above, or an embedding
                is not finite. The message counts images from 0.
        """
        if isinstance(images, Tensor):
            self._check_batch(images)
        elif isinstance(images, (str, os.PathLike, Image.Image, np.ndarray)):
            images = [images]
        else:
            images = list(images)
        if not len(images):
            if self._dimensions is None:  # only the model knows, so ask it once
                self._dimensions = self(np.zeros((1, 1, 3), np.uint8)).shape[1]
            return torch.empty(0, self._dimensions, dtype=torch.float32, device="cpu")

        parts = []
        with autocast(self.device, self.precision):
            for batch in self._batches(images):
                pixels = self.model.preprocess.normalize(batch.to(self.device).contiguous())
                parts.append(self.model.embed(pixels).float().cpu())
        embeddings = torch.cat(parts)
        finite = embeddings.isfinite().all(1)
        if not finite.all():
            raise ValueError(explain_not_finite(f"image {int(finite.int().argmin())}", self.precision))
        return embeddings

    def _batches(self, images: list[ImageLike] | Tensor) -> Iterator[Tensor]:
        for start in range(0, len(images), self.batch_size):
            part = images[start : start + self.batch_size]
            if not isinstance(part, Tensor):
                opened = [_open(image, number) for number, image in enumerate(part, start)]
                part = torch.from_numpy(np.stack(self._resize(opened))).permute(0, 3, 1, 2)
            yield part

    def _resize(self, images: list[Image.Image | str | os.PathLike[str]]) -> list[np.ndarray]:
        def resize(image: Image.Image | str | os.PathLike[str]) -> Image.Image:
            return self.model.preprocess.resize_pil(image if isinstance(image, Image.Image) else read_image(image))

        # Each object once: PIL reads an opened file only when it is used, which two threads cannot do together.
        unique = {id(image): image for image in images}
        if len(unique) == 1:
            return [np.asarray(resize(images[0]))] * len(images)
        # PIL decodes and resizes outside Python's global lock. Everything else holds it, and is
        # slower in threads. They are started for each call, because kept ones would not survive a fork.
        with ThreadPoolExecutor(min(_THREADS, len(unique))) as pool:
            resized = dict(zip(unique, map(np.asarray, pool.map(resize, unique.values())), strict=True))
        return [resized[id(image)] for image in images]

    def _check_batch(self, images: Tensor) -> None:
        size = self.model.preprocess.size
        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1:] != (3, *size):
            raise ValueError(
                f"A tensor must be a batch of RGB images for this model, uint8 [B, 3, {size[0]}, {size[1]}], "
                f"got {images.dtype} {list(images.shape)}. Images of other sizes can be given as a list of arrays"
            )


def _open(image: ImageLike, number: int) -> Image.Image | str | os.PathLike[str]:
    """Checks an image. Files are read later, in threads."""
    if isinstance(image, (str, os.PathLike, Image.Image)):
        return image
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"Image {number} must be a path, a PIL image or a uint8 [H, W, 3] array, got {type(image).__name__}"
        )
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError(f"Image {number} must be a uint8 [H, W, 3] array, got {image.dtype} {list(image.shape)}")
    return Image.fromarray(image)
