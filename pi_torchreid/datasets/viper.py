"""VIPeR, pedestrians seen by two cameras."""

from pathlib import Path

import numpy as np

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, OLD_DEFAULT_SEED, check_split, extract_dataset
from pi_torchreid.registry import DATASETS

__all__ = ["VIPeR"]

_SOURCE = f"VIPeR is expected in viper/VIPeR/, with the folders cam_a and cam_b. {GUIDE}"


@DATASETS.register("viper")
class VIPeR(Dataset):
    """VIPeR, pedestrians seen by two cameras.

    Read from ``viper/VIPeR/``: ``cam_a`` and ``cam_b``, with one ``.bmp`` each per person,
    matched by their sorted order.

    ``split`` is 0 to 19: ten random halves of the 632 people, each used twice, with
    ``cam_a`` as query (even) and as gallery (odd). Average the results of all.

    Reference: Gray et al. Evaluating Appearance Models for Recognition, Reacquisition, and
    Tracking. PETS 2007.
    """

    def __init__(self, root: str, split: int = 0) -> None:
        check_split("viper", split, 20)
        folder = Path(root) / "viper" / "VIPeR"
        extract_dataset(folder, "VIPeR.v1.0.zip", source=_SOURCE)
        cameras = [
            [(str(path), pid, camid, 0) for pid, path in enumerate(find_images(folder / name, "*.bmp", source=_SOURCE))]
            for camid, name in enumerate(("cam_a", "cam_b"))
        ]
        count = len(cameras[0])
        if len(cameras[1]) != count:
            raise ValueError(
                f"{folder} should have one image per person in each camera, got {count} and {len(cameras[1])}"
            )

        generator = np.random.RandomState(OLD_DEFAULT_SEED)
        for _ in range(split // 2 + 1):
            order = generator.permutation(count)
        training = set(order[: count // 2].tolist())
        self.train = [item for pair in zip(*cameras, strict=True) for item in pair if item[1] in training]
        tests = [[item for item in camera if item[1] not in training] for camera in cameras]
        self.query, self.gallery = tests if split % 2 == 0 else reversed(tests)
