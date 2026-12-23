"""Turning an image into model input."""

from dataclasses import dataclass
from typing import Any

from PIL import Image
import torch
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvf

__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "Preprocess"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Preprocess:
    """The image size and normalisation a backbone needs.

    Every backbone creates one, and training, evaluation and extraction all use it.
    Resizing and normalising are separate so that augmentations can run between them, and
    so that a whole batch can be normalised on the GPU.

    ``dataclasses.asdict`` gives the form stored in checkpoints, and
    ``Preprocess(**stored)`` reads it back.
    """

    size: tuple[int, int]  #: height, width
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    interpolation: str = "bilinear"  #: a torchvision InterpolationMode value

    def __post_init__(self) -> None:
        # JSON and YAML give lists.
        for name, length in (("size", 2), ("mean", 3), ("std", 3)):
            value = tuple(getattr(self, name))
            if len(value) != length:
                raise ValueError(f"Preprocess {name} needs {length} values, got {value}")
            object.__setattr__(self, name, value)
        if min(self.size) < 1:
            raise ValueError(f"Preprocess size must be positive, got {self.size}")
        if min(self.std) <= 0:
            raise ValueError(f"Preprocess std must be positive, got {self.std}")
        InterpolationMode(self.interpolation)  # raises ValueError for an unknown mode

    def resize(self, image: Image.Image | Tensor) -> Tensor:
        """Resizes a whole PIL image or ``uint8 [3, H, W]`` tensor to ``uint8 [3, *size]``.

        Nothing is cropped: ReID images are already tight crops. PIL images are resized
        before conversion, which is what existing torchreid weights were trained with.
        """
        if not isinstance(image, Tensor):
            return tvf.pil_to_tensor(self.resize_pil(image))
        if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"Expected a uint8 [3, H, W] tensor, got {image.dtype} {list(image.shape)}")
        return self._resize(image)

    def resize_pil(self, image: Image.Image) -> Image.Image:
        """Resizes like :meth:`resize`, and returns an RGB image of PIL."""
        return self._resize(image if image.mode == "RGB" else image.convert("RGB"))  # which would copy it

    def _resize(self, image: Any) -> Any:
        return tvf.resize(image, list(self.size), InterpolationMode(self.interpolation), antialias=True)

    def normalize(self, images: Tensor) -> Tensor:
        """Turns ``uint8 [..., 3, H, W]``, one image or a batch on any device, into model input."""
        images = tvf.to_dtype(images, torch.float32, scale=True)
        # Given lists, tvf.normalize copies them to a GPU and waits for all the work queued there.
        mean, std = (torch.tensor(v).to(images.device, non_blocking=True) for v in (self.mean, self.std))
        return tvf.normalize(images, mean, std)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        """Resizes and normalises one image."""
        return self.normalize(self.resize(image))
