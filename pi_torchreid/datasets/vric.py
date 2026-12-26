"""VRIC, vehicles in traffic cameras."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset
from pi_torchreid.datasets.files import GUIDE, check_flag, extract_dataset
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

    Args:
        validation: hold out training vehicles and test on them, to choose settings without the test
            vehicles. Give it for training and for testing. Of the vehicles in both views, every
            fifth is held out. All its images in one view are queries, by turns the near and the far
            view, and one image of the other view is the gallery.

    For research only, not for commercial purposes. The licence is that of UA-DETRAC, from which the
    images come. Reference: Kanaci et al. Vehicle Re-Identification in Context. GCPR 2018.
    """

    def __init__(self, root: str, validation: bool = False) -> None:
        check_flag("vric", "validation", validation)
        folder = Path(root) / "vric" / "VRIC"
        extract_dataset(folder, "VRIC.zip", url=_URL, source=_SOURCE, inner_folder=False)
        self.train, self.query, self.gallery = (_read(folder, part) for part in ("train", "probe", "gallery"))
        if validation:
            self.train, self.query, self.gallery = _hold_out(self.train)


def _read(folder: Path, part: str) -> list[Item]:
    file, images = folder / f"vric_{part}.txt", folder / f"{part}_images"
    for needed in (file, images):
        if not needed.exists():
            raise FileNotFoundError(f"There is no {needed}. {_SOURCE}")
    lines = (line.split() for line in file.read_text(encoding="utf-8").splitlines())
    return [(str(images / name), int(pid), int(camera) - 1, 0) for name, pid, camera in lines]


def _hold_out(items: list[Item]) -> tuple[list[Item], list[Item], list[Item]]:
    views: dict[int, dict[int, list[Item]]] = {}
    for item in sorted(items):
        views.setdefault(item[1], {}).setdefault(item[2], []).append(item)
    query, gallery = [], []
    held_out = [pid for pid in sorted(views) if len(views[pid]) == 2][::5]
    for number, pid in enumerate(held_out):
        near, far = (views[pid][camera] for camera in sorted(views[pid]))
        asked, searched = (near, far) if number % 2 == 0 else (far, near)
        query += asked
        gallery.append(searched[len(searched) // 2])
    excluded = set(held_out)
    return [item for item in items if item[1] not in excluded], query, gallery
