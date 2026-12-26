"""Datasets: where the images are, who is in them, and how results are scored.

Each module registers its dataset in ``DATASETS`` when imported here, and nothing is read
until a dataset is built. All of them:

- read files below ``root`` as described in their class. If they are missing, ABO,
  RandPerson, University-1652 and VRIC are downloaded, and any other raises a ``FileNotFoundError`` that names
  what is expected where, and where to get it. An archive put there by hand is extracted for
  ABO, CUHK01, GRID, i-LIDS, Market-1501, RandPerson, University-1652, VIPeR
  and VRIC;
- keep the original pids, adding an offset where parts were numbered separately;
- count cameras from 0;
- list images in an order that does not depend on the file system;
- take ``split``, if they have several, and reject a number that does not exist. Random
  splits come from a generator with a fixed seed, so they are the same everywhere, and are
  not written to disk.
"""

from pi_torchreid.datasets import (
    abo,
    cuhk01,
    cuhk02,
    cuhk03,
    cuhksysu,
    grid,
    ilids,
    market1501,
    msmt17,
    prid,
    randperson,
    sensereid,
    university1652,
    veri_carla,
    viper,
    vric,
)
from pi_torchreid.datasets.base import Dataset
from pi_torchreid.datasets.build import TrainingData, load_test_datasets, load_training_data

__all__ = ["Dataset", "TrainingData", "load_test_datasets", "load_training_data"]
