"""University-1652, buildings seen by drone and satellite."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, extract_dataset
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import Item

__all__ = ["University1652"]

_URL = "https://drive.google.com/uc?id=1iVnP4gjw-iHXa0KerZQ1IfIO0i1jADsR"
_SOURCE = (
    "University-1652 is expected in university1652/University-Release/, with the folders train, test/query_drone and "
    f"test/gallery_satellite. {GUIDE}"
)
_IMAGES = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
# No building is in both parts. This keeps them apart however they are numbered.
_TEST_PID_OFFSET = 10_000


@DATASETS.register("university1652")
class University1652(Dataset):
    """University-1652, buildings seen by drone and satellite.

    Read from ``university1652/University-Release/``: ``train/<view>/<building>/``, and for
    testing ``test/query_drone/<building>/`` and ``test/gallery_satellite/<building>/``.
    There are no camera labels. Files that are not images are skipped.

    1652 buildings of 72 universities.

    Reference: Zheng et al. University-1652: A Multi-view Multi-source Benchmark for
    Drone-based Geo-localization. ACM Multimedia 2020.
    """

    ignore_same_camera = False

    def __init__(self, root: str) -> None:
        folder = Path(root) / "university1652" / "University-Release"
        extract_dataset(folder, "University-Release.zip", url=_URL, source=_SOURCE)
        self.train = _list(folder / "train", "*/*/*")
        self.query = _list(folder / "test" / "query_drone", "*/*", _TEST_PID_OFFSET)
        self.gallery = _list(folder / "test" / "gallery_satellite", "*/*", _TEST_PID_OFFSET)


def _list(folder: Path, pattern: str, offset: int = 0) -> list[Item]:
    paths = find_images(folder, pattern, source=_SOURCE)
    return [(str(path), int(path.parent.name) + offset, 0, 0) for path in paths if path.suffix.lower() in _IMAGES]
