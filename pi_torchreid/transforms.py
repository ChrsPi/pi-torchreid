"""Augmentations for training, and degradations for testing robustness.

A transform is built as ``(**options)`` and called with one image: an RGB ``uint8``
``[3, H, W]`` tensor, already at the model's input size. It returns another of the same type
and size, and must not change its input. Normalisation follows later, on the device.

Transforms draw random numbers from the global generators of PyTorch, NumPy or Python, as
torchvision's do. :class:`TransformPipeline` seeds these for every image, so the result
depends only on the seed. A transform that keeps something between images breaks this; of the
ones here, only ``random_patch`` does.
"""

from collections import deque
from collections.abc import Callable, Sequence
import hashlib
import inspect
import math
import random

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import get_worker_info
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as tvf

from pi_torchreid.config import ComponentConfig
from pi_torchreid.preprocess import IMAGENET_MEAN
from pi_torchreid.registry import TRANSFORMS, construct

__all__ = [
    "GaussianNoise",
    "RandomCrop",
    "RandomErase",
    "RandomPatch",
    "Resolution",
    "TransformPipeline",
    "build_transforms",
]


class TransformPipeline:
    """Runs transforms one after another, reproducibly.

    For the length of one call, the global CPU generators of PyTorch, NumPy and Python are
    seeded from ``seed``. Then they get their previous state back, also after an error, so
    that reading images in the main process does not disturb training. CUDA's generators are
    never touched, which rules out ``torch.manual_seed``.

    In a worker process of a data loader the generators serve nothing else, and are left as
    they are: saving and restoring NumPy's takes a few percent of the time for an image.

    Args:
        transforms: may be empty. Then the image is returned as it is, and nothing is seeded.
        size: the height and width that every image has.
    """

    def __init__(self, transforms: Sequence[Callable[[Tensor], Tensor]], size: tuple[int, int]) -> None:
        self.transforms = list(transforms)
        self.size = tuple(size)

    def __call__(self, image: Tensor, seed: Sequence[int]) -> Tensor:
        """Transforms one image.

        Args:
            seed: whole numbers that identify this use of the image, such as
                ``(run seed, epoch, position)``. Different ones give unrelated results.

        Raises:
            ValueError: if the result is not ``uint8 [3, *size]``, naming the transforms.
        """
        if not self.transforms:
            return image
        if get_worker_info() is not None:
            return self._run(image, seed)
        states = torch.default_generator.get_state(), np.random.get_state(), random.getstate()
        try:
            return self._run(image, seed)
        finally:
            torch.default_generator.set_state(states[0])
            np.random.set_state(states[1])
            random.setstate(states[2])

    def try_out(self) -> None:
        """Transforms a blank image, to find mistakes before any image is read."""
        self(torch.zeros(3, *self.size, dtype=torch.uint8), (0,))

    def _run(self, image: Tensor, seed: Sequence[int]) -> Tensor:
        # A hash, because generators seeded with neighbouring numbers can give related results.
        digest = hashlib.blake2b(" ".join(map(str, seed)).encode(), digest_size=20).digest()
        torch.default_generator.manual_seed(int.from_bytes(digest[:8], "little"))
        random.seed(int.from_bytes(digest[8:16], "little"))
        np.random.seed(int.from_bytes(digest[16:], "little"))
        for transform in self.transforms:
            image = transform(image)
        if not isinstance(image, Tensor) or image.dtype != torch.uint8 or image.shape != (3, *self.size):
            result = f"{image.dtype} {list(image.shape)}" if isinstance(image, Tensor) else type(image).__name__
            names = ", ".join(type(transform).__name__ for transform in self.transforms)
            raise ValueError(
                f"Transforms must return uint8 images of size {[3, *self.size]}, but {names} gave {result}. "
                "Normalisation and conversion to float happen later, on the device"
            )
        return image


def build_transforms(configs: Sequence[ComponentConfig], size: tuple[int, int]) -> TransformPipeline:
    """Builds ``data.transforms`` or ``data.eval_transforms``, in the order given.

    A name is looked up in ``TRANSFORMS``, then among the classes of
    ``torchvision.transforms.v2``. If such a class takes a ``size`` and the config gives
    none, it gets ``size``, the model's input size. Its ``interpolation`` can be given as
    text, such as ``bilinear``.

    Options are checked with :func:`pi_torchreid.registry.construct`. An unknown name is a
    ``ValueError`` that lists the registered ones and mentions torchvision's. The transforms
    are tried on a blank image, because some options are only wrong for images of this size.
    """

    def build() -> TransformPipeline:
        return TransformPipeline([_build_transform(config.name, config.options, size) for config in configs], size)

    build().try_out()  # not the ones returned, because random_patch keeps what it has seen
    return build()


def _build_transform(name: str, options: dict, size: tuple[int, int]) -> Callable[[Tensor], Tensor]:
    if name in TRANSFORMS.names():
        return TRANSFORMS.build(name, **options)
    factory = getattr(v2, name, None)
    if not (inspect.isclass(factory) and issubclass(factory, v2.Transform)):
        raise ValueError(
            f"Unknown transform {name!r}. Available: {', '.join(TRANSFORMS.names())}, and any class of "
            "torchvision.transforms.v2, such as RandomHorizontalFlip or ColorJitter"
        )
    if "size" in inspect.signature(factory).parameters:
        options = {"size": list(size)} | options
    if isinstance(options.get("interpolation"), str):  # a config cannot hold torchvision's enum
        options = options | {
            "interpolation": construct(
                "interpolation", options["interpolation"], v2.InterpolationMode, options["interpolation"]
            )
        }
    return construct("transform", name, factory, **options)


def _check_share(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be from 0 to 1, got {value}")


def _check_range(name: str, value: Sequence[float], highest: float = math.inf) -> None:
    if len(value) != 2 or not 0 < value[0] <= value[1] <= highest:
        limit = "" if highest == math.inf else f" of at most {highest}"
        raise ValueError(f"{name} must be the smallest and largest value, two positive numbers{limit}, got {value}")


@TRANSFORMS.register("random_crop")
class RandomCrop:
    """Enlarges the image and cuts out a random part of the original size.

    ``scale`` is the enlargement of height and width: 1.125 turns 256x128 into 288x144.
    """

    def __init__(self, scale: float = 1.125) -> None:
        if not 1 < scale < math.inf:
            raise ValueError(f"scale must be greater than 1, got {scale}")
        self.scale = scale

    def __call__(self, image: Tensor) -> Tensor:
        height, width = image.shape[1:]
        enlarged = tvf.resize(image, [round(height * self.scale), round(width * self.scale)])
        top = random.randint(0, enlarged.shape[1] - height)
        left = random.randint(0, enlarged.shape[2] - width)
        return enlarged[:, top : top + height, left : left + width]


@TRANSFORMS.register("random_erase")
class RandomErase:
    """Covers a random rectangle with one colour, with probability ``p``.

    Args:
        scale: smallest and largest share of the image that is covered.
        ratio: smallest and largest height divided by width of the rectangle.
        colour: red, green and blue from 0 to 1, by default the average of ImageNet.

    Reference: Zhong et al. Random Erasing Data Augmentation. AAAI 2020.
    """

    def __init__(
        self,
        p: float = 0.5,
        scale: Sequence[float] = (0.02, 0.4),
        ratio: Sequence[float] = (0.3, 3.3),
        colour: Sequence[float] = IMAGENET_MEAN,
    ) -> None:
        _check_share("p", p)
        _check_range("scale", scale, highest=1)
        _check_range("ratio", ratio)
        if len(colour) != 3:
            raise ValueError(f"colour must be red, green and blue, got {colour}")
        for value in colour:
            _check_share("colour", value)
        self._erase = v2.RandomErasing(p, scale, ratio, value=[round(value * 255) for value in colour])

    def __call__(self, image: Tensor) -> Tensor:
        return self._erase(image)


@TRANSFORMS.register("random_patch")
class RandomPatch:
    """Pastes a random piece of an earlier image, with probability ``p``.

    Each worker process collects pieces of the images it has seen, up to ``pool_size``, and
    starts pasting once it has ``min_pool_size``. Results therefore also depend on
    ``data.workers`` and on what the worker did before, and a resumed run starts with an
    empty pool: runs with this transform cannot be repeated exactly.

    Args:
        pool_size: pieces to keep, the newest ones. At 256x128, 5000 take about 100 MB in
            each worker.
        area: smallest and largest share of the image that a piece covers.
        min_ratio: smallest height divided by width of a piece. The largest is its inverse.
        p_rotate: probability of turning the piece by up to 10 degrees.
        p_flip: probability of mirroring the piece.

    Reference: Zhou et al. Omni-Scale Feature Learning for Person Re-Identification. ICCV
    2019.
    """

    def __init__(
        self,
        p: float = 0.5,
        pool_size: int = 5000,
        min_pool_size: int = 100,
        area: Sequence[float] = (0.01, 0.5),
        min_ratio: float = 0.1,
        p_rotate: float = 0.5,
        p_flip: float = 0.5,
    ) -> None:
        for name, value in (("p", p), ("p_rotate", p_rotate), ("p_flip", p_flip)):
            _check_share(name, value)
        if not 1 <= min_pool_size <= pool_size:
            raise ValueError(f"min_pool_size must be from 1 to pool_size, got {min_pool_size} and {pool_size}")
        _check_range("area", area, highest=1)
        if not 0 < min_ratio <= 1:
            raise ValueError(f"min_ratio must be above 0 and at most 1, got {min_ratio}")
        self.p = p
        self.min_pool_size = min_pool_size
        self.area = area
        self.min_ratio = min_ratio
        self.p_rotate = p_rotate
        self.p_flip = p_flip
        self._pool: deque[Tensor] = deque(maxlen=pool_size)

    def __call__(self, image: Tensor) -> Tensor:
        height, width = image.shape[1:]
        shape = self._piece_shape(height, width)
        if shape is not None:
            left = random.randint(0, width - shape[1])
            top = random.randint(0, height - shape[0])
            # A copy, because a view would keep the whole image in memory.
            self._pool.append(image[:, top : top + shape[0], left : left + shape[1]].clone())
        if len(self._pool) < self.min_pool_size or random.random() >= self.p:
            return image

        piece = random.choice(self._pool)
        left = random.randint(0, width - piece.shape[2])
        top = random.randint(0, height - piece.shape[1])
        if random.random() < self.p_flip:
            piece = piece.flip(-1)
        if random.random() < self.p_rotate:
            turned = Image.fromarray(piece.permute(1, 2, 0).numpy()).rotate(random.randint(-10, 10))
            piece = tvf.pil_to_tensor(turned)
        image = image.clone()
        image[:, top : top + piece.shape[1], left : left + piece.shape[2]] = piece
        return image

    def _piece_shape(self, height: int, width: int) -> tuple[int, int] | None:
        for _ in range(100):  # many shapes are higher or wider than the image
            area = random.uniform(*self.area) * height * width
            ratio = random.uniform(self.min_ratio, 1 / self.min_ratio)
            shape = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
            if 0 < shape[0] < height and 0 < shape[1] < width:
                return shape
        return None


# --- degradations, the same for every image ---------------------------------------------


@TRANSFORMS.register("resolution")
class Resolution:
    """Shrinks the image by ``scale`` and enlarges it again, like a camera with fewer pixels."""

    def __init__(self, scale: float = 0.5) -> None:
        if not 0 < scale < 1:
            raise ValueError(f"scale must be between 0 and 1, got {scale}")
        self.scale = scale

    def __call__(self, image: Tensor) -> Tensor:
        size = list(image.shape[1:])
        small = tvf.resize(image, [max(1, int(length * self.scale)) for length in size])
        return tvf.resize(small, size)


@TRANSFORMS.register("gaussian_noise")
class GaussianNoise:
    """Adds noise to every value. ``std`` is relative to the full range of brightness.

    torchvision's class of this name accepts only floating-point images.
    """

    def __init__(self, std: float = 0.1) -> None:
        if not 0 <= std < math.inf:
            raise ValueError(f"std must not be negative, got {std}")
        self.std = std

    def __call__(self, image: Tensor) -> Tensor:
        noise = torch.randn(image.shape).mul_(self.std * 255)
        return noise.add_(image).round_().clamp_(0, 255).to(torch.uint8)


@TRANSFORMS.register("gaussian_blur")
def _gaussian_blur(sigma: float = 2.0) -> v2.Transform:
    """Blurs with a standard deviation of ``sigma`` pixels."""
    return v2.GaussianBlur(2 * math.ceil(3 * sigma) + 1, sigma)  # reaches three standard deviations


@TRANSFORMS.register("jpeg")
def _jpeg(quality: int = 50) -> v2.Transform:
    """Compresses the image with a JPEG quality from 1 to 100."""
    return v2.JPEG(quality)


@TRANSFORMS.register("grayscale")
def _grayscale() -> v2.Transform:
    """Removes colour. torchvision's ``Grayscale`` would return one channel by default."""
    return v2.Grayscale(num_output_channels=3)


@TRANSFORMS.register("rotation")
def _rotation(angle: float = 10.0) -> v2.Transform:
    """Turns the image anticlockwise by ``angle`` degrees, with black corners."""
    return v2.RandomRotation((angle, angle))


@TRANSFORMS.register("brightness")
def _brightness(factor: float = 0.7) -> v2.Transform:
    """Multiplies the brightness: below 1 is darker."""
    return v2.ColorJitter(brightness=(factor, factor))


@TRANSFORMS.register("contrast")
def _contrast(factor: float = 0.5) -> v2.Transform:
    """Multiplies the contrast: below 1 is flatter."""
    return v2.ColorJitter(contrast=(factor, factor))
