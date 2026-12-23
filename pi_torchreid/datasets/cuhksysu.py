"""CUHK-SYSU, a person search dataset, for training only."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, parse_names
from pi_torchreid.registry import DATASETS

__all__ = ["CUHKSYSU"]

_SOURCE = f"CUHK-SYSU is expected in cuhksysu/cropped_images/. {GUIDE}"


@DATASETS.register("cuhksysu")
class CUHKSYSU(Dataset):
    """CUHK-SYSU, a person search dataset, for training only.

    Read from ``cuhksysu/cropped_images/``, whose names start with the person, as in
    ``p11422_s16929_1.jpg``. There are no camera labels.

    11934 people; 34574 images.

    Reference: Xiao et al. End-to-End Deep Learning for Person Search. arXiv 2016.
    """

    train_only = True

    def __init__(self, root: str) -> None:
        images = find_images(Path(root) / "cuhksysu" / "cropped_images", source=_SOURCE)
        self.train = [(path, pid, 0, 0) for path, pid in parse_names(images, r"^p(\d+)_")]
