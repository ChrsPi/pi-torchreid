"""Scoring a model on the test datasets of a config."""

from collections.abc import Mapping
import logging
from numbers import Real
import time
from typing import TYPE_CHECKING, Any

from torch import Tensor

from pi_torchreid.config import Config
from pi_torchreid.evaluation.distance import distance_function
from pi_torchreid.evaluation.embedding import embed_images, labels
from pi_torchreid.evaluation.reranking import check_memory
from pi_torchreid.model import ReIDModel
from pi_torchreid.transforms import TransformPipeline, build_transforms
from pi_torchreid.types import EmbeddingSet

if TYPE_CHECKING:  # datasets import the scoring module of this package
    from pi_torchreid.datasets.base import Dataset

__all__ = ["evaluate"]

logger = logging.getLogger(__name__)


def evaluate(
    model: ReIDModel, config: Config, datasets: "Mapping[str, Dataset] | None" = None
) -> dict[str, dict[str, float]]:
    """Embeds and scores every test dataset, on the device the model is on.

    Uses all of ``config.eval`` except ``every``, and of ``config.data`` the ``root``,
    ``test``, ``eval_transforms`` and ``workers``. ``config.train.seed`` seeds random
    transforms. The preprocessing is the model's own.

    For each dataset, it embeds ``query`` and ``gallery``, then calls ``dataset.evaluate``
    with a function from :func:`~pi_torchreid.evaluation.distance.distance_function`. An
    image that is listed more than once is embedded once. It logs the scores, and the number
    of images embedded per second. Like :func:`~pi_torchreid.evaluation.embedding.embed_images`,
    it changes nothing that a training run would notice.

    Args:
        datasets: to use these instead of loading ``config.data.test``. The trainer does, so
            that folders are read once.

    Returns:
        Dataset name -> metric name -> value, in the order of the datasets. This is the form
        of ``results`` in :func:`pi_torchreid.checkpoint.save_model`.

    Raises:
        TypeError: if a dataset's ``evaluate`` does not return numbers by name.
    """
    if datasets is None:
        from pi_torchreid.datasets.build import load_test_datasets  # datasets import this package

        datasets = load_test_datasets(config.data)
    transforms = None
    if config.data.eval_transforms:
        transforms = build_transforms(config.data.eval_transforms, model.preprocess.size)
    distance = distance_function(config.eval.metric, rerank=config.eval.rerank, device=next(model.parameters()).device)

    results = {}
    for name, dataset in datasets.items():
        query, gallery = _embed(model, config, name, dataset, transforms)
        results[name] = _plain_scores(dataset.evaluate(query, gallery, distance), name)
    if results:
        logger.info("Results:\n%s", _table(results))
    return results


def check_evaluation(config: Config, size: tuple[int, int], datasets: "Mapping[str, Dataset]") -> None:
    """Finds mistakes that :func:`evaluate` would otherwise report only after a long training.

    Args:
        size: the model's input size.

    Raises:
        ValueError, TypeError: if a transform in ``data.eval_transforms`` cannot be built.
        MemoryError: if ``eval.rerank`` needs more memory than there is.
    """
    from pi_torchreid.datasets.base import Dataset  # datasets import this package

    build_transforms(config.data.eval_transforms, size)
    for dataset in datasets.values():
        # A protocol of its own may compare only small parts of the images with each other.
        if config.eval.rerank and type(dataset).evaluate is Dataset.evaluate:
            check_memory(len(dataset.query) + len(dataset.gallery))


def _embed(
    model: ReIDModel, config: Config, name: str, dataset: "Dataset", transforms: TransformPipeline | None
) -> tuple[EmbeddingSet, EmbeddingSet]:
    """Embeds query and gallery together, so that worker processes start only once."""
    items = [*dataset.query, *dataset.gallery]
    queries = len(dataset.query)
    unique = list({item[0]: item for item in items}.values())
    start = time.perf_counter()
    images = embed_images(
        model,
        unique,
        batch_size=config.eval.batch_size,
        workers=config.data.workers,
        transforms=transforms,
        seed=config.train.seed,
    )
    speed = len(unique) / (time.perf_counter() - start)
    logger.info("%s: embedded %d images, %.0f per second", name, len(unique), speed)
    if len(unique) == len(items):  # the usual case needs no copy, which could take gigabytes
        return images[:queries], images[queries:]
    row = {item[0]: i for i, item in enumerate(unique)}
    return tuple(
        EmbeddingSet(images.embeddings[[row[item[0]] for item in part]], *labels(part))
        for part in (dataset.query, dataset.gallery)
    )


def _plain_scores(scores: Any, name: str) -> dict[str, float]:
    problem = f"evaluate() of dataset {name!r} must return numbers by name"
    if not isinstance(scores, Mapping):
        raise TypeError(f"{problem}, got {type(scores).__name__}")
    for metric, value in scores.items():
        is_number = isinstance(value, Real) or (isinstance(value, Tensor) and value.numel() == 1)
        if not isinstance(metric, str) or not is_number:
            raise TypeError(f"{problem}, got {metric!r}: {value!r}")
    return {metric: float(value) for metric, value in scores.items()}


def _table(results: Mapping[str, Mapping[str, float]]) -> str:
    """One row per metric, because a dataset can have many of its own."""
    metrics = dict.fromkeys(metric for scores in results.values() for metric in scores)
    first = max(map(len, metrics), default=0)
    lines = [" " * first + "".join(f"  {name:>8}" for name in results)]
    for metric in metrics:
        cells = (f"{scores[metric]:.4f}" if metric in scores else "-" for scores in results.values())
        lines.append(
            f"{metric:<{first}}"
            + "".join(f"  {cell:>{max(8, len(name))}}" for name, cell in zip(results, cells, strict=True))
        )
    return "\n".join(lines)
