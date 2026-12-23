"""SenseReID, for testing only."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, parse_names
from pi_torchreid.registry import DATASETS

__all__ = ["SenseReID"]

_SOURCE = f"SenseReID is expected in sensereid/SenseReID/, with the folders test_probe and test_gallery. {GUIDE}"


@DATASETS.register("sensereid")
class SenseReID(Dataset):
    """SenseReID, for testing only.

    Read from ``sensereid/SenseReID/``: ``test_probe`` and ``test_gallery``, with names like
    ``00001_0.jpg``, the pid and the camera. ``train`` is empty, and only ``all_images``
    trains on it.

    522 query people with 1040 images, 1717 gallery people with 3388.

    Reference: Zhao et al. Spindle Net: Person Re-identification with Human Body Region
    Guided Feature Decomposition and Fusion. CVPR 2017.
    """

    def __init__(self, root: str) -> None:
        self.query, self.gallery = (
            [
                (path, pid, camid, 0)
                for path, pid, camid in parse_names(
                    find_images(Path(root) / "sensereid" / "SenseReID" / name, source=_SOURCE), r"^(\d+)_(\d+)\."
                )
            ]
            for name in ("test_probe", "test_gallery")
        )
