"""Exporting a model to ONNX, for programs without PyTorch."""

from collections.abc import Iterator
from contextlib import contextmanager
import copy
import json
import logging
import os
from pathlib import Path
from typing import Literal
import warnings

import torch
from torch import Tensor, nn

from pi_torchreid.model import ReIDModel
from pi_torchreid.writing import replace_file

__all__ = ["export_onnx"]

logger = logging.getLogger(__name__)


class _Pixels(nn.Module):
    """Puts normalisation in front of a model, so that whoever uses the file cannot get it wrong."""

    def __init__(self, model: ReIDModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: Tensor) -> Tensor:
        return self.model.embed(self.model.preprocess.normalize(images))


def export_onnx(model: ReIDModel, out: str | os.PathLike[str], *, metric: Literal["cosine", "euclidean"]) -> None:
    """Writes a model as one ONNX file that turns pixels into embeddings.

    - Input ``images``: ``uint8 [B, 3, H, W]``, RGB with values from 0 to 255, resized to the model's
      input size. ``B`` is free. Normalisation is part of the file.
    - Output ``embeddings``: ``float32 [B, D]``, not normalised, equal to
      :meth:`~pi_torchreid.ReIDModel.embed` in eval mode up to rounding.
    - Metadata, all text: ``size``, the height and width as in ``[256, 128]``; ``interpolation``,
      how to resize, such as ``bicubic``; and ``metric``, how to compare embeddings.

    Resize the whole image as PIL does, which averages pixels when it shrinks an image. Most
    functions of OpenCV do not, and give other embeddings.

    The model itself is not changed. ``out`` is replaced once the new file is complete.

    Args:
        metric: ``header.metric`` of the file the model was loaded from.

    Raises:
        ImportError: if PyTorch is older than 2.8, or the ``export`` extra is not installed.
        ValueError: if ``out`` does not end in ``.onnx``, which also protects a model given by mistake.
    """
    if Path(out).suffix != ".onnx":
        raise ValueError(f"The new file must end in .onnx, got {os.fspath(out)!r}")
    if torch.__version__ < (2, 8):  # older exporters fail for many models, or fix the batch size
        raise ImportError(f"Exporting to ONNX needs PyTorch 2.8 or newer, and this is {torch.__version__}")
    try:
        import onnxscript  # noqa: F401  PyTorch uses it
    except ImportError as error:
        raise ImportError("Exporting to ONNX needs onnxscript: pip install 'pi-torchreid[export]'") from error

    preprocess = model.preprocess
    with _quiet_exporter():
        program = torch.onnx.export(
            _Pixels(copy.deepcopy(model).cpu()).eval(),
            (torch.zeros(2, 3, *preprocess.size, dtype=torch.uint8),),
            input_names=["images"],
            output_names=["embeddings"],
            # The file also takes one image. PyTorch treats 1 as a special size only while exporting.
            dynamic_shapes={"images": {0: torch.export.Dim("batch", min=2)}},
            dynamo=True,
            verbose=False,
        )
    program.model.metadata_props.update(
        {"size": json.dumps(preprocess.size), "interpolation": preprocess.interpolation, "metric": metric}
    )
    replace_file(out, lambda file: program.save(file, external_data=False))
    logger.info(
        "Wrote %s for uint8 RGB images of %dx%d, resized with %s interpolation",
        out,
        *preprocess.size,
        preprocess.interpolation,
    )


@contextmanager
def _quiet_exporter() -> Iterator[None]:
    """Hides warnings of PyTorch about its own code and about operators that no model here has."""
    exporter = logging.getLogger("torch.onnx")
    before = exporter.level
    exporter.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            yield
    finally:
        exporter.setLevel(before)
