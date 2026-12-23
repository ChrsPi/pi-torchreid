"""QMUL i-LIDS, people in an airport."""

from pathlib import Path
import random

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, OLD_DEFAULT_SEED, check_split, extract_dataset, parse_names
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import Item

__all__ = ["ILIDS"]

_SOURCE = f"i-LIDS is expected in ilids/i-LIDS_Pedestrian/Persons/. {GUIDE}"


@DATASETS.register("ilids")
class ILIDS(Dataset):
    """QMUL i-LIDS, people in an airport.

    Read from ``ilids/i-LIDS_Pedestrian/Persons/``, whose names are the pid (four digits),
    camera (three digits) and more. ``split`` is 0 to 9: random halves of the people. Each
    test person has one random query and one random gallery image. Average the results of
    all.

    119 people; 476 images.

    Reference: Zheng et al. Associating Groups of People. BMVC 2009.
    """

    def __init__(self, root: str, split: int = 0) -> None:
        check_split("ilids", split, 10)
        folder = Path(root) / "ilids" / "i-LIDS_Pedestrian"
        extract_dataset(folder, "i-LIDS_Pedestrian.tgz", source=_SOURCE)
        people: dict[int, list[Item]] = {}
        images = find_images(folder / "Persons", source=_SOURCE)
        for path, pid, camera in parse_names(images, r"^(\d{4})(\d{3})"):
            people.setdefault(pid, []).append((path, pid, camera - 1, 0))
        # With an image more or less, the random splits would silently be others.
        if (len(people), len(images)) != (119, 476):
            raise ValueError(f"{folder} should have 476 images of 119 people, got {len(images)} of {len(people)}")

        generator = random.Random(OLD_DEFAULT_SEED)
        for _ in range(split + 1):
            order = list(people)
            generator.shuffle(order)
            training, testing = order[: len(order) // 2], order[len(order) // 2 :]
            pairs = [generator.sample(people[pid], 2) for pid in testing]
        self.train = [item for pid in training for item in people[pid]]
        self.query, self.gallery = map(list, zip(*pairs, strict=True))
