"""Market-1501, people on a campus."""

from pathlib import Path

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, check_flag, extract_dataset, parse_names
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import Item

__all__ = ["Market1501"]

_SOURCE = (
    "Market-1501 is expected in market1501/Market-1501-v15.09.15/, with the folders bounding_box_train, query and "
    f"bounding_box_test, and images for the 500k distractors. {GUIDE}"
)


@DATASETS.register("market1501")
class Market1501(Dataset):
    """Market-1501, people on a campus.

    Read from ``market1501/Market-1501-v15.09.15/``: ``bounding_box_train``, ``query`` and
    ``bounding_box_test``, whose names start like ``0002_c1``. ``distractors`` adds the 500k
    images of ``images`` to the gallery. Images with pid -1 are left out everywhere, and
    those with pid 0 are junk.

    1501 people, 6 cameras; 12936 training, 3368 query and 15913 gallery images.

    Reference: Zheng et al. Scalable Person Re-identification: A Benchmark. ICCV 2015.
    """

    junk_pids = frozenset({0})

    def __init__(self, root: str, distractors: bool = False) -> None:
        check_flag("market1501", "distractors", distractors)
        folder = Path(root) / "market1501" / "Market-1501-v15.09.15"
        extract_dataset(folder, "Market-1501-v15.09.15.zip", source=_SOURCE)
        self.train = _list(folder / "bounding_box_train")
        self.query = _list(folder / "query")
        self.gallery = _list(folder / "bounding_box_test")
        if distractors:
            self.gallery += _list(folder / "images")


def _list(folder: Path) -> list[Item]:
    items = []
    for path, pid, camera in parse_names(find_images(folder, source=_SOURCE), r"(-?\d+)_c([1-6])"):
        if not -1 <= pid <= 1501:
            raise ValueError(f"Market-1501 has pids -1 to 1501, got {path}")
        if pid != -1:
            items.append((path, pid, camera - 1, 0))
    return items
