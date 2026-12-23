"""Measuring how fast a config trains and embeds, without a dataset."""

from collections.abc import Callable
import statistics
import time
from typing import Any

import torch

from pi_torchreid.config import Config
from pi_torchreid.datasets.base import Dataset
from pi_torchreid.datasets.build import TrainingData
from pi_torchreid.loading import to_device
from pi_torchreid.model import autocast, pick_device
from pi_torchreid.registry import TRAINERS
from pi_torchreid.training import Trainer, repeatable_convolutions
from pi_torchreid.types import Batch, Item

__all__ = ["benchmark"]

_INDIVIDUALS = 751  # those of Market-1501; the size of the classifiers depends on it
_SECONDS = 3  # that one timing should take


def benchmark(config: Config, *, device: torch.device | str | None = None) -> dict[str, Any]:
    """Measures a config on random images, with random weights. Nothing is read or downloaded.

    Training is the whole ``training_step`` of ``config.train.trainer``, as in the last epoch,
    when everything learns that will. Inference is ``model.embed`` without gradients. Both get
    the same batch of ``train.batch_size`` images, which is already on the device, and
    calculate in ``train.precision``. Reading images is not part of it. Each speed is the
    median of three timings.

    Uses the sections ``model``, except ``init``, ``losses`` and ``optim``, and
    ``train.compile``, ``train.precision``, ``train.batch_size`` and ``train.trainer``.

    Returns:
        The figures and what they belong to, by name.

        - ``device``, ``precision``, ``batch_size`` and ``input_size``: what was measured.
        - ``parameters``: weights of the model, with classifiers for 751 individuals.
        - ``embedding_size``: numbers per image.
        - ``training_images_per_second`` and ``inference_images_per_second``.
        - ``training_memory_gb``: the most memory that tensors took on the GPU while training,
          in units of 10^9 bytes, or None on a CPU.

    Raises:
        ValueError: if the trainer does not extend :class:`Trainer`, whose steps this uses.
    """
    trainer_class = TRAINERS.get(config.train.trainer)
    if not (isinstance(trainer_class, type) and issubclass(trainer_class, Trainer)):
        raise ValueError(f"Trainer {config.train.trainer!r} does not extend pi_torchreid.Trainer, so it has no step")

    class WithoutImages(trainer_class):
        def load_data(self) -> tuple[TrainingData, dict[str, Dataset]]:
            return TrainingData([], _INDIVIDUALS), {}

        def build_loader(self, items: list[Item]) -> None:
            return None

    device = pick_device(device)
    on_gpu = device.type == "cuda"
    if on_gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model_config = config.model.model_copy(update={"init": "random"})
    config = config.model_copy(update={"model": model_config})
    trainer = WithoutImages(config, "unused", state=None, device=device)  # only run() writes there
    trainer.epoch = config.train.epochs - 1
    trainer.start_epoch()
    for group in trainer.optimizer.param_groups:
        group["lr"] = 0.0  # the same work, but random images cannot make the weights diverge

    model, count = trainer.model, config.train.batch_size
    size = model.preprocess.size
    images = torch.randint(256, (count, 3, *size), dtype=torch.uint8)
    pids = torch.arange(count) % max(2, count // 4) % _INDIVIDUALS  # four images each, as the losses expect
    batch = Batch(images, pids, torch.arange(count) % 2, torch.zeros_like(pids), [""] * count)
    batch = to_device(batch, device, model.preprocess)

    with repeatable_convolutions():
        training = _images_per_second(lambda: trainer.training_step(batch), count, device)
    memory = torch.cuda.max_memory_allocated(device) if on_gpu else None

    model.eval()
    with torch.no_grad(), autocast(device, config.train.precision):
        embedding_size = model.embed(batch.images).shape[1]
        inference = _images_per_second(lambda: model.embed(batch.images), count, device)
    return {
        "device": torch.cuda.get_device_name(device) if on_gpu else str(device),
        "precision": config.train.precision,
        "batch_size": count,
        "input_size": list(size),
        "parameters": sum(p.numel() for p in model.parameters()),
        "embedding_size": embedding_size,
        "training_images_per_second": training,
        "training_memory_gb": None if memory is None else memory / 1e9,
        "inference_images_per_second": inference,
    }


def _images_per_second(step: Callable[[], Any], images: int, device: torch.device) -> float:
    def seconds(steps: int) -> float:
        start = time.perf_counter()
        for _ in range(steps):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - start

    seconds(1)  # reserves memory, and compiles if asked to
    steps = max(1, round(_SECONDS / (seconds(3) / 3)))
    return images * steps / statistics.median(seconds(steps) for _ in range(3))
