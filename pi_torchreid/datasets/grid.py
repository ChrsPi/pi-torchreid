"""QMUL GRID, people in an underground station."""

from pathlib import Path

from scipy.io import loadmat

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, check_split, extract_dataset, parse_names
from pi_torchreid.registry import DATASETS

__all__ = ["GRID"]

_SOURCE = (
    "GRID is expected in grid/underground_reid/, with the folders probe and gallery and the file "
    f"features_and_partitions.mat. {GUIDE}"
)


@DATASETS.register("grid")
class GRID(Dataset):
    """QMUL GRID, people in an underground station.

    Read from ``grid/underground_reid/``: ``probe``, ``gallery`` and the ten splits (0 to 9)
    in ``features_and_partitions.mat``. Average the results of all. Pid 0 is people who are
    only in the gallery.

    250 people in pairs and 775 more gallery images, 8 cameras.

    Reference: Loy et al. Multi-camera Activity Correlation Analysis. CVPR 2009.
    """

    junk_pids = frozenset({0})

    def __init__(self, root: str, split: int = 0) -> None:
        check_split("grid", split, 10)
        folder = Path(root) / "grid" / "underground_reid"
        extract_dataset(folder, "underground_reid.zip", source=_SOURCE)
        partitions = folder / "features_and_partitions.mat"
        if not partitions.is_file():
            raise FileNotFoundError(f"There is no {partitions}. {_SOURCE}")
        # Only the partitions are read: the features in the same file are large. The third
        # field of each holds the training pids.
        cells = loadmat(partitions, variable_names=["trainIdxAll"])["trainIdxAll"][0]
        training = set(cells[split][0][0][2][0].tolist())
        if len(training) != 125:
            raise ValueError(f"Expected 125 training people in split {split} of {partitions}, got {len(training)}")

        probe, gallery = (
            [
                (path, pid, camera - 1, 0)
                for path, pid, camera in parse_names(
                    find_images(folder / name, "*.jpeg", source=_SOURCE), r"^(\d+)_(\d+)_"
                )
            ]
            for name in ("probe", "gallery")
        )
        self.train = [item for item in (*probe, *gallery) if item[1] in training]
        self.query = [item for item in probe if item[1] not in training]
        self.gallery = [item for item in gallery if item[1] not in training]
