"""CUHK01, people seen by two cameras."""

from pathlib import Path

import numpy as np

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, OLD_DEFAULT_SEED, check_split, extract_dataset, parse_names
from pi_torchreid.registry import DATASETS

__all__ = ["CUHK01"]

_SOURCE = f"CUHK01 is expected in cuhk01/campus/, or as cuhk01/CUHK01.zip. {GUIDE}"


@DATASETS.register("cuhk01")
class CUHK01(Dataset):
    """CUHK01, people seen by two cameras.

    Read from ``cuhk01/campus/``, whose names are the pid and the image, as in
    ``0001001.png``. Images 1 and 2 are from the first camera, 3 and 4 from the second. The
    folder is extracted from ``cuhk01/CUHK01.zip`` if it is missing.

    ``split`` is 0 to 19: ten random halves of the 971 people, each used twice, with the
    first camera as query (even) and as gallery (odd). Average the results of all. Some people
    are also in CUHK02.

    Reference: Li et al. Human Reidentification with Transferred Metric Learning. ACCV 2012.
    """

    def __init__(self, root: str, split: int = 0) -> None:
        check_split("cuhk01", split, 20)
        folder = Path(root) / "cuhk01" / "campus"
        extract_dataset(folder, "CUHK01.zip", source=_SOURCE)
        images = parse_names(find_images(folder, "*.png", source=_SOURCE), r"^(\d{4})(\d{3})")
        items = [(path, pid, (number - 1) // 2, 0) for path, pid, number in images]

        pids = np.array(sorted({pid for _, pid, _, _ in items}))
        generator = np.random.RandomState(OLD_DEFAULT_SEED)
        for _ in range(split // 2 + 1):
            order = generator.permutation(len(pids))
        training = set(pids[order[: len(pids) // 2]].tolist())

        self.train = [item for item in items if item[1] in training]
        cameras = [[item for item in items if item[1] not in training and item[2] == camera] for camera in (0, 1)]
        self.query, self.gallery = cameras if split % 2 == 0 else reversed(cameras)
