"""VRIC, vehicles in traffic cameras."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset
from pi_torchreid.datasets.files import GUIDE, extract_dataset
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import Item

__all__ = ["VRIC"]

_SOURCE = f"VRIC is expected in vric/VRIC/, or as vric/VRIC.zip. {GUIDE}"
_URL = "https://drive.google.com/uc?id=1tR5K40bqpT6icSU7eVMqL2LGmiApZ0tD"


@DATASETS.register("vric")
class VRIC(Dataset):
    """VRIC (Vehicle Re-Identification in Context), vehicles in traffic cameras.

    Read from ``vric/VRIC/``, with the folders ``train_images``, ``probe_images`` and
    ``gallery_images``, and the lists ``vric_train.txt``, ``vric_probe.txt`` and
    ``vric_gallery.txt``, whose lines are the file, vehicle and camera. The folder is extracted
    from ``vric/VRIC.zip``, which is downloaded if it is missing.

    2811 training and 2811 test vehicles; 54808 training, 2811 query and 2811 gallery images. Each
    test vehicle has one query and one gallery image, so its mAP is the mean of 1 / rank. The
    lists have 120 cameras: the near and the far view of each of the 60 real ones.

    For research only. Reference: Kanaci et al. Vehicle Re-Identification in Context. GCPR 2018.
    """

    def __init__(self, root: str) -> None:
        folder = Path(root) / "vric" / "VRIC"
        extract_dataset(folder, "VRIC.zip", url=_URL, source=_SOURCE, inner_folder=False)
        self.train, self.query, self.gallery = (_read(folder, part) for part in ("train", "probe", "gallery"))


def _read(folder: Path, part: str) -> list[Item]:
    file = folder / f"vric_{part}.txt"
    if not file.is_file():
        raise FileNotFoundError(f"There is no {file}. {_SOURCE}")
    lines = (line.split() for line in file.read_text(encoding="utf-8").splitlines())
    return [(str(folder / f"{part}_images" / name), int(pid), int(camera) - 1, 0) for name, pid, camera in lines]
