"""Loading and converting the checkpoints of torchreid and of this library before its new file format."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
import logging
import os
from pathlib import Path
from textwrap import shorten
import threading
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from pi_torchreid.backbones.osnet import VARIANTS
from pi_torchreid.checkpoint import save_model
from pi_torchreid.config import Config
from pi_torchreid.model import ReIDModel, build_model
from pi_torchreid.preprocess import IMAGENET_MEAN, IMAGENET_STD

__all__ = ["ARCHITECTURES", "convert_torchreid", "load_torchreid", "read_torchreid"]

logger = logging.getLogger(__name__)
_safe_globals_lock = threading.Lock()

# torchreid name -> backbone and head
_LINEAR = {"name": "linear"}
ARCHITECTURES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "resnet50": ({"name": "resnet50"}, _LINEAR),
    "resnet50_fc512": ({"name": "resnet50", "last_stride": 1, "fc_dim": 512}, _LINEAR),
    "resnet50_ibn_a": ({"name": "resnet50", "ibn": "a"}, _LINEAR),
    "resnet50_ibn_b": ({"name": "resnet50", "ibn": "b"}, _LINEAR),
    "pcb_p4": ({"name": "resnet50", "last_stride": 1}, {"name": "pcb", "parts": 4}),
    "pcb_p6": ({"name": "resnet50", "last_stride": 1}, {"name": "pcb", "parts": 6}),
    **{name: ({"name": name}, _LINEAR) for name in VARIANTS},
}
DEFAULTS: dict[str, Any] = {
    "input_size": (256, 128),
    "mean": IMAGENET_MEAN,
    "std": IMAGENET_STD,
    "metric": "euclidean",
}


def convert_torchreid(path: str | os.PathLike[str], arch: str, out: str | os.PathLike[str], **settings: Any) -> None:
    """Writes an old checkpoint as a ``model.safetensors``, for every use of a new one.

    Takes the settings of :func:`read_torchreid`. The new file names no training data, results
    or licence of the weights, because the old one does not record them.

    Raises:
        ValueError: if ``out`` does not end in ``.safetensors``, which also protects the old file.
    """
    if Path(out).suffix != ".safetensors":
        raise ValueError(f"The new file must end in .safetensors, got {os.fspath(out)!r}")
    model, config, num_classes = read_torchreid(path, arch, **settings)
    save_model(out, model, config, num_classes)
    logger.info("Wrote %s: %s with %d classes, compared by %s distance", out, arch, num_classes, config.eval.metric)


def load_torchreid(path: str | os.PathLike[str], arch: str, **settings: Any) -> ReIDModel:
    """Loads an old checkpoint into a new model, on the CPU and in eval mode.

    Takes the settings of :func:`read_torchreid`, and returns only the model.
    """
    return read_torchreid(path, arch, **settings)[0]


def read_torchreid(
    path: str | os.PathLike[str],
    arch: str,
    *,
    input_size: tuple[int, int] | None = None,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    metric: Literal["cosine", "euclidean"] | None = None,
) -> tuple[ReIDModel, Config, int]:
    """Reads an old checkpoint as a model, its config and its number of identities.

    These are what :func:`pi_torchreid.checkpoint.save_model` needs to write a new file.
    Every tensor in the old file must fit ``arch``, one of ``ARCHITECTURES``.

    Old files record neither preprocessing nor metric. What is not given here is assumed
    to be torchreid's default (256x128, ImageNet mean and std, Euclidean distance), and a
    warning says so. Nor do they record how they were trained, so that part of the config
    holds this library's defaults and means nothing.
    """
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown torchreid architecture {arch!r}. Available: {', '.join(sorted(ARCHITECTURES))}")
    given = {"input_size": input_size, "mean": mean, "std": std, "metric": metric}
    used = {name: DEFAULTS[name] if value is None else value for name, value in given.items()}
    backbone, head = ARCHITECTURES[arch]
    config = Config.model_validate(
        {
            "model": {"init": "random", "input_size": used["input_size"], "backbone": backbone, "head": head},
            "eval": {"metric": used["metric"]},
        }
    )

    weights = _read_weights(path)
    # In OSNet, conv5 is part of the backbone.
    classifier, head_prefixes = "classifier.weight", ("classifier.",)
    if head["name"] == "pcb":
        classifier, head_prefixes = "classifier.0.weight", ("classifier.", "conv5.")
    if classifier not in weights:
        raise ValueError(f"{path} is not a {arch!r} checkpoint: it has no {classifier!r}")
    num_classes = len(weights[classifier])

    model = build_model(config.model, num_classes)
    try:
        model.load_state_dict(
            {("head." if name.startswith(head_prefixes) else "backbone.") + name: x for name, x in weights.items()}
        )
    except RuntimeError as error:
        reason = shorten(str(error).partition("\n")[2], 300, placeholder=" ...")  # it can name hundreds of tensors
        raise ValueError(f"{path} is not a {arch!r} checkpoint, but perhaps one of another model. {reason}") from error
    model.backbone.preprocess = replace(model.preprocess, mean=used["mean"], std=used["std"])

    assumed = ", ".join(f"{name}={used[name]}" for name, value in given.items() if value is None)
    if assumed:
        logger.warning("%s does not record its preprocessing or metric. Assumed %s", path, assumed)
    return model.eval(), config, num_classes


def _read_weights(path: str | os.PathLike[str]) -> dict[str, Tensor]:
    if Path(path).suffix == ".safetensors":
        raise ValueError(f"{path} is not an old checkpoint. A model.safetensors of this library needs no conversion")
    file = Path(path).expanduser()
    try:
        with _allow_numpy_float32():
            try:
                checkpoint = torch.load(file, map_location="cpu", weights_only=True)
            except UnicodeDecodeError:  # a byte string, written by Python 2
                checkpoint = torch.load(file, map_location="cpu", weights_only=True, encoding="latin1")
    except OSError:
        raise
    except Exception as error:
        # Without the text of the error, which advises unsafe loading.
        raise ValueError(
            f"{path} is not a readable torchreid checkpoint. It may be damaged, or hold more than weights, which is "
            "not loaded because it could run code"
        ) from error
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get("state_dict", checkpoint)
    if not isinstance(checkpoint, dict) or not all(isinstance(value, Tensor) for value in checkpoint.values()):
        raise ValueError(f"{path} holds no model weights: expected a state dict, or a dict with a 'state_dict' entry")
    return {name.removeprefix("module."): value for name, value in checkpoint.items()}


@contextmanager
def _allow_numpy_float32() -> Iterator[None]:
    """Lets ``weights_only`` loading accept ``numpy.float32`` numbers inside this context.

    torchreid saved ``rank1`` as one. NumPy 1 and 2 pickle its constructor under different module
    paths. Types that the caller already allowed are left alone, because leaving
    ``safe_globals`` removes what it was given. PyTorch's list is shared by all threads, so
    only one thread at a time may be in here.
    """
    scalar = np.float32(0).__reduce__()[0]
    needed = [
        (scalar, "numpy._core.multiarray.scalar"),
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype(np.float32)),
    ]
    with _safe_globals_lock:
        allowed = torch.serialization.get_safe_globals()
        with torch.serialization.safe_globals([item for item in needed if item not in allowed]):
            yield
