"""Turning images into embeddings."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import logging
import time
from typing import Literal

import torch
from torch import Tensor, nn

from pi_torchreid.loading import evaluation_loader, to_device
from pi_torchreid.model import ReIDModel, autocast, set_memory_format
from pi_torchreid.transforms import TransformPipeline
from pi_torchreid.types import EmbeddingSet, Item

__all__ = ["embed_images"]

_PROGRESS_EVERY = 30  # seconds between messages

logger = logging.getLogger(__name__)


def embed_images(
    model: ReIDModel,
    items: Sequence[Item],
    *,
    batch_size: int = 100,
    workers: int = 8,
    transforms: TransformPipeline | None = None,
    seed: int = 1,
    precision: Literal["fp32", "bf16", "fp16"] = "fp32",
) -> EmbeddingSet:
    """Runs ``model.embed`` on images, in eval mode, on the model's device.

    Reads with :func:`pi_torchreid.loading.evaluation_loader`, and returns one row per
    item, in order. For images without labels, use any numbers as labels.

    May be called in the middle of training: the mode of every submodule and the global
    random states are left as they were. Gradients are off through ``torch.no_grad``, not
    ``inference_mode``, whose tensors could not be used in training if a backbone caches one.
    On a GPU, the weights may get another memory format, see
    :func:`~pi_torchreid.model.set_memory_format`.

    Args:
        precision: how the model calculates; embeddings are always float32. The default is
            what torchreid used, so scores can be compared. ``bf16`` and ``fp16`` use
            autocast. They are faster where the GPU, and not reading images, takes the time,
            and shift scores slightly. The autocast of a caller has no effect.

    Raises:
        ValueError: if ``items`` is empty, or an embedding is not finite. The message names
            the first image it happened to.
    """
    if not items:
        raise ValueError("There are no images to embed")
    device = next(model.parameters()).device
    in_precision = autocast(device, precision)
    set_memory_format(model)
    loader = evaluation_loader(
        items,
        model.preprocess,
        transforms,
        batch_size=batch_size,
        workers=workers,
        seed=seed,
        pin_memory=device.type == "cuda",
    )

    embeddings = torch.empty(0)
    done = 0
    start = reported = time.perf_counter()
    with (
        torch.no_grad(),
        eval_mode(model),
        torch.random.fork_rng(devices=[device] if device.type == "cuda" else []),
        in_precision,
    ):
        for batch in loader:
            images = to_device(batch, device, model.preprocess).images
            part = model.embed(images).float().cpu()
            finite = part.isfinite().all(1)
            if not finite.all():
                raise ValueError(explain_not_finite(batch.paths[int(finite.int().argmin())], precision))
            if not done:  # Joining all batches at the end would need twice the memory.
                embeddings = torch.empty(len(items), part.shape[1])
            embeddings[done : done + len(part)] = part
            done += len(part)
            now = time.perf_counter()
            if now - reported > _PROGRESS_EVERY:
                reported = now
                logger.info("Embedded %d of %d images, %.0f per second", done, len(items), done / (now - start))
    return EmbeddingSet(embeddings, *labels(items))


def labels(items: Sequence[Item]) -> tuple[Tensor, Tensor, Tensor]:
    """Returns the pids, camids and dsetids of some images."""
    pids, camids, dsetids = (torch.tensor([item[i] for item in items], dtype=torch.int64) for i in (1, 2, 3))
    return pids, camids, dsetids


@contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """Sets the flags themselves: ``train`` and ``eval`` may be overridden, or do more than this."""
    modes = {module: module.training for module in model.modules()}
    try:
        for module in modes:
            module.training = False
        yield
    finally:
        for module, training in modes.items():
            module.training = training


def explain_not_finite(image: str, precision: str) -> str:
    message = f"The embedding of {image} is not finite. "
    if precision == "fp16":
        return message + "The model's values may be too large for fp16; use bf16 or fp32"
    return message + (
        "The model's weights or batch-norm statistics are probably broken, most often because training "
        "diverged. Try a lower learning rate or a longer warmup"
    )
