"""From the ``data`` section of a config to training images and test datasets."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import logging
from numbers import Integral
import os
import random

import numpy as np
import torch

from pi_torchreid.config import DataConfig, DatasetConfig
from pi_torchreid.datasets.base import Dataset
from pi_torchreid.registry import DATASETS, unused_name
from pi_torchreid.types import Item

__all__ = ["TrainingData", "check_test_images", "load_test_datasets", "load_training_data"]

logger = logging.getLogger(__name__)


@dataclass
class TrainingData:
    """The images of all training datasets, with labels renumbered from 0 without gaps.

    A number belongs to one dataset only: the first dataset has the lowest pids, camids and
    dsetids, the next continues after them. Two variants of one dataset, such as CUHK03
    detected and labelled, therefore count as different individuals. Within a dataset the
    original order is kept, so pids 7, 3 and 12 become 1, 0 and 2.
    """

    items: list[Item]
    num_classes: int  # number of pids

    def fingerprint(self, root: str) -> str:
        """Returns the number of images and a code for their names, labels and order.

        Two runs with the same text train on the same images, also if ``root`` has moved.
        """
        folder = os.path.join(os.path.abspath(os.path.expanduser(root)), "")
        digest = hashlib.sha256()
        for path, *labels in self.items:
            path = os.path.abspath(path)
            name = path[len(folder) :] if path.startswith(folder) else os.path.basename(path)
            digest.update(f"{name.replace(os.sep, '/')}\n{labels}\n".encode(errors="surrogatepass"))
        return f"{len(self.items)} images ({digest.hexdigest()[:16]})"


def load_training_data(config: DataConfig) -> TrainingData:
    """Loads the datasets in ``config.train`` and joins what they train on.

    That is ``dataset.train``, or ``dataset.all_images()`` if ``all_images`` is set. Images
    with a pid in ``junk_pids`` are left out in both cases. A dataset with several dsetids
    keeps them apart, so ``dsetids`` can count more sources than there are datasets.

    ``root`` is given to each dataset with ``~`` expanded. The sizes of each dataset are
    logged.

    Raises:
        TypeError: if a registered dataset does not extend :class:`pi_torchreid.Dataset`, or an option
            is unknown.
        ValueError: if ``config.train`` is empty, if two datasets share an image, or if one
            has nothing to train on or lists images in another form.
    """
    if not config.train:
        raise ValueError("data.train is empty; name at least one dataset to train on")
    joined: list[Item] = []
    counts = [0, 0, 0]  # pids, camids and dsetids so far
    known: dict[str, str] = {}  # file -> dataset
    for entry in config.train:
        dataset = _build(entry, config.root)
        images = dataset.all_images() if entry.all_images else dataset.train
        images = [image for image in images if image[1] not in dataset.junk_pids]
        if not images:
            hint = "" if entry.all_images else "; set all_images: true to train on its query and gallery images"
            raise ValueError(f"Dataset {entry.name!r} has no training images{hint}")
        logger.info("Training on %s: %s", entry.name, _describe(images))

        paths, *labels = zip(*images, strict=True)
        files = _files(paths)
        if shared := known.keys() & files.keys():
            example = min(shared, key=files.__getitem__)
            raise ValueError(
                f"data.train lists {len(shared)} images twice, in {known[example]!r} and {entry.name!r}, such as "
                f"{files[example]}. Each individual would get two labels. Name every image in one dataset only"
            )
        known |= dict.fromkeys(files, entry.name)
        renumbered = []
        for i, column in enumerate(labels):
            new = {label: counts[i] + position for position, label in enumerate(sorted(set(column)))}
            renumbered.append([new[label] for label in column])
            counts[i] += len(new)
        joined.extend(zip(paths, *renumbered, strict=True))
    return TrainingData(joined, num_classes=counts[0])


def load_test_datasets(config: DataConfig) -> dict[str, Dataset]:
    """Loads the datasets in ``config.test``, in that order, with their labels as they are.

    The keys name the datasets in results. They are the registered names; if a name occurs
    again, with other options, its later uses are ``cuhk03_2``, ``cuhk03_3`` and so on.

    ``root`` and errors are as for :func:`load_training_data`. A dataset that is
    ``train_only``, or whose query or gallery is empty, is a ``ValueError``. An empty
    ``config.test`` gives an empty result.
    """
    datasets: dict[str, Dataset] = {}
    for entry in config.test:
        dataset = _build(entry, config.root)
        if dataset.train_only:
            raise ValueError(f"Dataset {entry.name!r} is only for training; remove it from data.test")
        for part in ("query", "gallery"):
            if not getattr(dataset, part):
                raise ValueError(f"Dataset {entry.name!r} cannot be tested on: its {part} is empty")
        name = unused_name(entry.name, datasets)
        datasets[name] = dataset
        logger.info("Testing on %s: query %s; gallery %s", name, _describe(dataset.query), _describe(dataset.gallery))
    return datasets


def check_test_images(data: TrainingData, tests: Mapping[str, Dataset]) -> None:
    """Makes sure that no query image is trained on, which would give scores that are too good.

    The gallery may hold training images, because closed-set protocols search them.

    Raises:
        ValueError: naming the test dataset and what to change.
    """
    if not tests:
        return
    trained = _files(item[0] for item in data.items)
    for name, dataset in tests.items():
        query = _files(item[0] for item in dataset.query)
        if shared := query.keys() & trained.keys():
            raise ValueError(
                f"{len(shared)} of the {len(query)} query images of {name!r} are also training images, such as "
                f"{min(query[file] for file in shared)}, so its scores would mean nothing. Remove it from data.test, or do not train on "
                "these images: check all_images, and that data.train and data.test use the same split"
            )


def _files(paths: Iterable[str]) -> dict[str, str]:
    """Maps the file that each path leads to, with links followed, to that path.

    Two datasets can name one image differently, for example through a linked folder.
    """
    folders: dict[str, str] = {}  # following links takes long, and many images share a folder
    files = {}
    for path in paths:
        folder, name = os.path.split(path)
        if folder not in folders:
            folders[folder] = os.path.realpath(folder)
        file = os.path.join(folders[folder], name)
        files[os.path.realpath(file) if os.path.islink(file) else file] = path
    return files


@contextmanager
def _same_random_numbers() -> Iterator[None]:
    """Seeds the global generators with a fixed number, and gives them their state back."""
    states = random.getstate(), np.random.get_state(), torch.default_generator.get_state()
    try:
        random.seed(0)
        np.random.seed(0)
        torch.default_generator.manual_seed(0)  # torch.manual_seed would also change the GPU's
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.default_generator.set_state(states[2])


def _build(entry: DatasetConfig, root: str) -> Dataset:
    # A dataset is built once to train on and once to test on, and again when a run is resumed.
    # If it splits its images at random, each time must give the same split.
    try:
        with _same_random_numbers():
            dataset = DATASETS.build(entry.name, os.path.expanduser(root), **entry.options)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{error}\nDatasets are searched for in data.root, which is {root}") from error
    if not isinstance(dataset, Dataset):
        raise TypeError(f"Dataset {entry.name!r} must extend pi_torchreid.Dataset, got {type(dataset).__name__}")
    for part in ("train", "query", "gallery"):
        for image in getattr(dataset, part):
            if len(image) != 4 or not all(isinstance(label, Integral) for label in image[1:]):
                raise ValueError(
                    f"Dataset {entry.name!r}: images are (path, pid, camid, dsetid) with whole numbers, "
                    f"but {part} has {image!r}"
                )
    return dataset


def _describe(images: Sequence[Item]) -> str:
    pids, cameras = {image[1] for image in images}, {image[2] for image in images}
    return f"{len(images)} images of {len(pids)} individuals from {len(cameras)} cameras"
