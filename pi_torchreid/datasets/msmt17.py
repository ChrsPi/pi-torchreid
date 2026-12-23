"""MSMT17, people indoors and outdoors."""

from pathlib import Path
import re

from pi_torchreid.datasets.base import Dataset
from pi_torchreid.datasets.files import GUIDE
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import Item

__all__ = ["MSMT17"]

_SOURCE = (
    "MSMT17 is expected in msmt17/MSMT17_V1/, with the folders train and test, or in msmt17/MSMT17_V2/, with "
    "mask_train_v2 and mask_test_v2, and in either with list_train.txt, list_val.txt, list_query.txt and "
    f"list_gallery.txt. {GUIDE}"
)
# Training and test people are both numbered from 0.
_TEST_PID_OFFSET = 10_000


@DATASETS.register("msmt17")
class MSMT17(Dataset):
    """MSMT17, people indoors and outdoors.

    Read from ``msmt17/MSMT17_V1/`` (folders ``train`` and ``test``) or, if that is absent,
    ``msmt17/MSMT17_V2/`` (``mask_train_v2`` and ``mask_test_v2``), as listed in
    ``list_train.txt``, ``list_val.txt``, ``list_query.txt`` and ``list_gallery.txt``.

    Test pids are numbered separately in those files, so they get an offset. Results are
    usually reported without training on the images of ``list_val.txt``: only
    ``all_images: true`` includes them.

    4101 people, 15 cameras; 30248 training, 2373 validation, 11659 query and 82161 gallery
    images.

    Reference: Wei et al. Person Transfer GAN to Bridge Domain Gap for Person
    Re-Identification. CVPR 2018.
    """

    def __init__(self, root: str) -> None:
        folder, train, test = Path(root) / "msmt17" / "MSMT17_V1", "train", "test"
        if not folder.is_dir():
            folder, train, test = Path(root) / "msmt17" / "MSMT17_V2", "mask_train_v2", "mask_test_v2"
        self.train = _read(folder / "list_train.txt", folder / train)
        self.validation = _read(folder / "list_val.txt", folder / train)
        self.query = _read(folder / "list_query.txt", folder / test, _TEST_PID_OFFSET)
        self.gallery = _read(folder / "list_gallery.txt", folder / test, _TEST_PID_OFFSET)

    def all_images(self) -> list[Item]:
        return [*super().all_images(), *self.validation]


def _read(names: Path, images: Path, offset: int = 0) -> list[Item]:
    """Reads lines such as ``0000/0000_000_01_0303morning_0015_0.jpg 0``, where 01 is the camera."""
    for path in (names, images):
        if not path.exists():
            raise FileNotFoundError(f"There is no {path}. {_SOURCE}")
    items = []
    for number, line in enumerate(names.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([^_]+_[^_]+_(\d+)_\S+)\s+(\d+)", line.strip())
        if match is None:
            raise ValueError(f"{names}, line {number}: expected an image and its pid, got {line!r}")
        name, camera, pid = match.groups()
        items.append((str(images / name), int(pid) + offset, int(camera) - 1, 0))
    return items
