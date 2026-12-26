"""Amazon Berkeley Objects, products in catalogue photos."""

import csv
import lzma
from pathlib import Path

from pi_torchreid.datasets.base import Dataset
from pi_torchreid.datasets.files import GUIDE, check_flag, download, extract_dataset
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import Item

__all__ = ["ABO"]

_SOURCE = (
    "Amazon Berkeley Objects is expected in abo/images/, or as abo/abo-images-small.tar, with abo/abo-mvr.csv.xz. "
    f"{GUIDE}"
)
_URL = "https://amazon-berkeley-objects.s3.amazonaws.com"


@DATASETS.register("abo")
class ABO(Dataset):
    """Amazon Berkeley Objects, products in catalogue photos.

    Read from ``abo/images/small/``, with sides of at most 256 pixels, and the split in ``abo/abo-mvr.csv.xz``. The images are extracted from ``abo/abo-images-small.tar``.
    Both files are downloaded if they are missing.

    The split is the official one for retrieval, without its rendered images, which are only in
    an archive of 271 GB. 49,066 training products with 187,912 images, 854 validation products
    with 4707 and 836 test products with 4313. Each validation or test image is a query, and all
    the others are its gallery. The few products with a single image are not scored. The paper does not say which images are in its gallery, so
    its results cannot be compared directly.

    The licence is CC BY 4.0. Credit Amazon.com for the images, and the authors for the dataset.

    There are no camera labels. Each image counts as a camera of its own, and so a query does
    not find itself.

    Args:
        validation: test on the validation products. Choose settings with them, and use the test
            products only for the final result.

    Reference: Collins et al. ABO: Dataset and Benchmarks for Real-World 3D Object Understanding.
    CVPR 2022.
    """

    def __init__(self, root: str, validation: bool = False) -> None:
        check_flag("abo", "validation", validation)
        folder = Path(root) / "abo"
        split = folder / "abo-mvr.csv.xz"
        if not split.is_file():
            download(f"{_URL}/benchmarks/{split.name}", split, _SOURCE)
        extract_dataset(
            folder / "images", "abo-images-small.tar", url=f"{_URL}/archives/abo-images-small.tar", source=_SOURCE
        )
        images = folder / "images" / "small"
        if not images.is_dir():
            raise FileNotFoundError(f"There is no {images}. {_SOURCE}")
        with lzma.open(split, "rt", encoding="utf-8", newline="") as file:
            rows = [row for row in csv.DictReader(file) if row["image_type"] == "image"]
        parts: dict[str, list[Item]] = {"train": [], "val-target": [], "test-target": []}
        for number, row in enumerate(rows):
            path = str(images / row["path"])
            parts[row["split_set"]].append((path, int(row["class_id"]), number, 0))
        self._parts = parts
        self.train = parts["train"]
        self.query = self.gallery = parts["val-target" if validation else "test-target"]

    def all_images(self) -> list[Item]:
        """Returns the images of all three parts, whatever ``validation`` is."""
        return [item for part in self._parts.values() for item in part]
