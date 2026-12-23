"""Pictures of where a model finds the features of an image."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from pi_torchreid.evaluation.embedding import eval_mode
from pi_torchreid.loading import evaluation_loader, to_device
from pi_torchreid.model import ReIDModel, autocast
from pi_torchreid.types import Item

__all__ = ["save_activation_maps"]

_GAP = 10
# From weak to strong: dark blue, blue, cyan, yellow, red, dark red.
_COLOURS = np.array([(0, 0, 128), (0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 0), (128, 0, 0)])
_PLACES = (0, 0.125, 0.375, 0.625, 0.875, 1)  # where each of them is, from 0 to 1


def save_activation_maps(
    folder: str | Path, model: ReIDModel, images: Sequence[Item], *, batch_size: int = 100, workers: int = 8
) -> None:
    """Writes one JPEG per image: the image as the model gets it, its map, and both on top of each other.

    A map is calculated from the backbone's ``patches``:

    - With a class token, as in most ViTs, it is the cosine similarity of each patch with it. The
      class token describes the whole image, so this shows which places the description is about.
    - Otherwise it is the sum of the squares of all channels, which shows where a CNN finds
      most. It says little about a ViT without a class token that ends in a normalisation, such
      as SigLIP2, because that gives every patch about the same length.

    Colours go from blue for the lowest value of an image to red for its highest, so they cannot
    be compared between images. Heads are not considered. The files are numbered and named like
    those of :func:`~pi_torchreid.evaluation.save_ranked_images`. ``folder`` is created if needed,
    and the model is left as it was.

    Args:
        images: such as ``dataset.query[:20]``.
        batch_size, workers: see :func:`~pi_torchreid.evaluation.embed_images`.

    Reference: Zagoruyko and Komodakis. Paying More Attention to Attention: Improving the
    Performance of Convolutional Neural Networks via Attention Transfer. ICLR 2017.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    loader = evaluation_loader(images, model.preprocess, batch_size=batch_size, workers=workers, seed=1)
    number = 0
    with torch.no_grad(), eval_mode(model), autocast(device, "fp32"):
        for batch in loader:
            features = model.backbone(to_device(batch, device, model.preprocess).images)
            if features.cls is None:
                maps = features.patches.square().sum(1)
            else:
                maps = torch.cosine_similarity(features.patches, features.cls[:, :, None, None], dim=1)
            for image, values, path in zip(batch.images, maps.cpu().numpy(), batch.paths, strict=True):
                pixels = image.permute(1, 2, 0).numpy()
                heat = _heat(values, pixels.shape[:2])
                blend = np.round(0.3 * pixels + 0.7 * heat).astype(np.uint8)
                gap = np.full((len(pixels), _GAP, 3), 255, np.uint8)
                picture = Image.fromarray(np.concatenate([pixels, gap, heat, gap, blend], 1))
                picture.save(folder / f"{number:05d}_{Path(path).stem}.jpg", quality=90)
                number += 1


def _heat(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Enlarges a map to the size of an image and colours it."""
    height, width = size
    values = np.asarray(Image.fromarray(values).resize((width, height), Image.Resampling.BICUBIC))
    lowest, highest = values.min(), values.max()
    share = (values - lowest) / ((highest - lowest) or 1)
    return np.stack([np.interp(share, _PLACES, channel) for channel in _COLOURS.T], -1).round().astype(np.uint8)
