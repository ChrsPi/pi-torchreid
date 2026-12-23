"""CUHK02, people seen by five pairs of cameras."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, parse_names
from pi_torchreid.registry import DATASETS

__all__ = ["CUHK02"]

_SOURCE = f"CUHK02 is expected in cuhk02/Dataset/, with the folders P1 to P5, each with cam1 and cam2. {GUIDE}"


@DATASETS.register("cuhk02")
class CUHK02(Dataset):
    """CUHK02, people seen by five pairs of cameras.

    Read from ``cuhk02/Dataset/P1`` to ``P5``, each with ``cam1`` and ``cam2``. The first
    four pairs are for training; the last is the test set, ``cam1`` as query. Each pair
    numbers its people from 1, so each gets an offset.

    1816 people, 10 cameras; 7264 images. Some people are also in CUHK01.

    Reference: Li and Wang. Locally Aligned Feature Transforms across Views. CVPR 2013.
    """

    def __init__(self, root: str) -> None:
        parts = []
        for pair in range(5):
            for camera in range(2):
                folder = Path(root) / "cuhk02" / "Dataset" / f"P{pair + 1}" / f"cam{camera + 1}"
                images = parse_names(find_images(folder, "*.png", source=_SOURCE), r"^(\d+)_")
                parts.append([(path, pid + 10_000 * pair, 2 * pair + camera, 0) for path, pid in images])
        *training, self.query, self.gallery = parts
        self.train = [item for part in training for item in part]
