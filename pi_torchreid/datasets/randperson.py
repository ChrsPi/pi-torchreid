"""RandPerson, rendered people seen by 19 cameras."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, check_flag, extract_dataset, parse_names
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import Item

__all__ = ["RandPerson"]

_SOURCE = (
    "RandPerson is expected in randperson/randperson_subset/randperson_subset/, or as "
    f"randperson/randperson_subset.tar.gz. {GUIDE}"
)
_URL = "https://drive.google.com/uc?id=1qIFvTPt1q37_xWeGbFumZag6uAx9c4--"
_CAMERAS = 4  # the most in one scene


@DATASETS.register("randperson")
class RandPerson(Dataset):
    """RandPerson, rendered people seen by 19 cameras.

    The subset of 132,145 images that its authors trained on. Read from
    ``randperson/randperson_subset/randperson_subset/``, whose names are the pid, scene, camera
    and frame, as in ``000017_s10_c03_f000264.jpg``. The folder is extracted from
    ``randperson/randperson_subset.tar.gz``, which is downloaded if it is missing.

    The authors only trained on it, so this split is our own. The first 3000 or so of the 8000
    people wear natural clothes and the others generated patterns, and people with neighbouring
    numbers can look alike. Blocks of 100 numbers therefore go in turn to training, training,
    validation and test: 4000, 2000 and 2000 people. Of the images of a person in the order of
    their names, those at ``pid % 8`` and every eighth after it are queries, and the others are
    the gallery.

    Args:
        validation: test on the validation people. Choose settings with them, and use the test
            people only for the final result.

    Reference: Wang et al. Surpassing Real-World Source Training Data: Random 3D Characters for
    Generalizable Person Re-Identification. ACM Multimedia 2020.
    """

    def __init__(self, root: str, validation: bool = False) -> None:
        check_flag("randperson", "validation", validation)
        folder = Path(root) / "randperson" / "randperson_subset"
        extract_dataset(folder, "randperson_subset.tar.gz", url=_URL, source=_SOURCE)
        paths = find_images(folder / "randperson_subset", source=_SOURCE)
        self._items: list[Item] = [
            (path, pid, scene * _CAMERAS + camera, 0)
            for path, pid, scene, camera in parse_names(paths, r"^(\d{6})_s(\d{2})_c(\d{2})_f\d{6}\.jpg$")
        ]

        tested = 2 if validation else 3
        self.train, self.query, self.gallery = [], [], []
        seen: dict[int, int] = {}
        for item in self._items:
            pid = item[1]
            block = pid // 100 % 4
            if block < 2:
                self.train.append(item)
            elif block == tested:
                position = seen[pid] = seen.get(pid, -1) + 1
                (self.query if position % 8 == pid % 8 else self.gallery).append(item)

    def all_images(self) -> list[Item]:
        """Returns the images of all 8000 people."""
        return self._items
