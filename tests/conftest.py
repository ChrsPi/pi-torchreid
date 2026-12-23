"""A small backbone, head and dataset, so that the library can be tested without any real ones."""

import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from pi_torchreid import (
    BACKBONES,
    DATASETS,
    HEADS,
    Backbone,
    BackboneOutput,
    Config,
    Dataset,
    Preprocess,
    ReIDOutput,
)
from pi_torchreid.datasets.base import find_images

# On Linux with Python 3.14, processes that read images start from a server. Without this, each
# of them would import PyTorch again, which takes longer than most tests.
if multiprocessing.get_start_method() == "forkserver":
    multiprocessing.set_forkserver_preload(["pi_torchreid"])


class ToyBackbone(Backbone):
    source = "toy/weights"
    licence = "mit"

    def __init__(self, input_size, pretrained, width=8, cls_token=False):
        super().__init__()
        self.preprocess = Preprocess(input_size or (32, 16))
        self.pretrained = pretrained
        self.conv = nn.Conv2d(3, width, 3, stride=4, padding=1)
        self.bn = nn.BatchNorm2d(width)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(width, 2 * width)
        self.cls_token = nn.Parameter(torch.randn(1, 1, width)) if cls_token else None

    def forward(self, images):
        patches = self.dropout(self.bn(self.conv(images)))
        cls = None if self.cls_token is None else self.cls_token[:, 0].expand(len(images), -1)
        return BackboneOutput(self.fc(patches.mean((2, 3))), patches, cls)


class ToyHead(nn.Module):
    def __init__(self, info, num_classes, scale=1.0):
        super().__init__()
        self.info = info
        self.scale = scale
        self.classifier = nn.Linear(info.pooled_dim, num_classes)

    def forward(self, features):
        embedding = features.pooled * self.scale
        return ReIDOutput(embedding, {"global": self.classifier(embedding)}, {"global": embedding})


@pytest.fixture
def toy_components(monkeypatch):
    """Registers ``toy`` as a backbone and a head for one test."""
    monkeypatch.setitem(BACKBONES._factories, "toy", ToyBackbone)
    monkeypatch.setitem(HEADS._factories, "toy", ToyHead)


# --- images on disk ------------------------------------------------------------------

SOURCES = ("a", "b")
CAMERAS = 3
IMAGES_PER_CAMERA = 4
TRAIN_PIDS, TEST_PIDS = range(1, 7), range(7, 11)


class ToyDataset(Dataset):
    """People in plain clothes, from one or both of two sources.

    Both sources number their people and cameras from 1, so that one built from each has
    the same labels: ``{name: toy, sources: [a]}`` and ``{name: toy, sources: [b]}``. One
    built from both keeps them apart, and ``dsetid`` is the source.

    Each source has 6 training people and 4 test people, who are not the same. Everyone has
    4 images from each of 3 cameras; for test people the first of these is the query. The
    gallery also has 3 images of nobody, with pid 0.
    """

    junk_pids = frozenset({0})

    def __init__(self, root, sources=("a",)):
        lists = {"train": [], "query": [], "gallery": []}
        for dsetid, source in enumerate(sources):
            for name, items in lists.items():
                for path in find_images(Path(root) / "toy" / source / name, "*.png", source="toy_data makes it"):
                    pid, camid, _ = map(int, path.stem.split("_"))
                    items.append((str(path), pid and pid + 100 * dsetid, camid - 1 + CAMERAS * dsetid, dsetid))
        self.train, self.query, self.gallery = lists.values()


def _make_toy_images(root):
    """Writes small images of people in a shirt and trousers.

    Red and green tell people apart, and blue tells cameras apart. An untrained model finds
    the same camera instead of the same person; a trained one learns to ignore blue, also for
    people it has not seen.
    """
    random = np.random.default_rng(0)
    people = [(source, pid) for source in SOURCES for pid in (0, *TRAIN_PIDS, *TEST_PIDS)]
    colours = random.permutation(25)[: len(people)]  # cells of a 5x5 grid of red and green
    for (source, pid), colour in zip(people, colours, strict=True):
        name = "train" if pid in TRAIN_PIDS else "gallery"
        for camera in range(CAMERAS):
            for number in range(1 if pid == 0 else IMAGES_PER_CAMERA):
                folder = root / "toy" / source / ("query" if pid in TEST_PIDS and number == 0 else name)
                folder.mkdir(parents=True, exist_ok=True)
                image = np.empty((40, 20, 3))
                image[:] = 50 + 40 * (colour // 5), 50 + 40 * (colour % 5), 20 + 100 * camera
                image[20:] *= 0.8
                image += random.normal(0, 12, image.shape)
                path = folder / f"{pid:04d}_{camera + 1}_{number}.png"
                Image.fromarray(image.clip(0, 255).astype(np.uint8)).save(path)


@pytest.fixture(scope="session")
def _toy_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets")
    _make_toy_images(root)
    return root


@pytest.fixture
def toy_data(_toy_root, monkeypatch):
    """Registers the dataset ``toy`` for one test, and returns the ``root`` its images are in."""
    monkeypatch.setitem(DATASETS._factories, "toy", ToyDataset)
    return str(_toy_root)


def toy_run_config(root, **sections):
    """A run on both sources of the toy dataset that takes about a second on a CPU.

    Before training, rank 1 is 0. Afterwards it is close to 1.

    ``sections`` are merged into it, as in ``toy_run_config(root, train={"epochs": 1})``; ``losses`` replaces the default list.
    Use it with the fixtures ``toy_components`` and ``toy_data``.
    """
    config = {
        "model": {"init": "random", "backbone": {"name": "toy", "width": 32}, "head": {"name": "bnneck"}},
        "data": {
            "root": root,
            "train": [{"name": "toy", "sources": ["a"]}, {"name": "toy", "sources": ["b"]}],
            "test": [{"name": "toy", "sources": ["a", "b"]}],
            "workers": 0,
        },
        "optim": {"lr": 0.01},
        "train": {"epochs": 3, "batch_size": 16, "warmup_epochs": 1, "precision": "fp32"},
        "eval": {"metric": "euclidean"},
    }
    for section, values in sections.items():
        config[section] = values if isinstance(values, list) else config.get(section, {}) | values
    return Config.model_validate(config)
