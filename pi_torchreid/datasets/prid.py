"""PRID 2011, single-shot version."""

from pathlib import Path
import random

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, OLD_DEFAULT_SEED, check_split, parse_names
from pi_torchreid.registry import DATASETS

__all__ = ["PRID"]

_SOURCE = f"PRID 2011 is expected in prid2011/prid_2011/single_shot/, with the folders cam_a and cam_b. {GUIDE}"


@DATASETS.register("prid")
class PRID(Dataset):
    """PRID 2011, single-shot version.

    Read from ``prid2011/prid_2011/single_shot/``: ``cam_a`` (query) and ``cam_b``
    (gallery), with names like ``person_0001.png``. People 1 to 200 are in both. ``split``
    is 0 to 9: a random 100 of them for training, the rest for testing. Average the results
    of all. People 201 to 749 are gallery images from ``cam_b`` alone, and junk.

    Reference: Hirzer et al. Person Re-Identification by Descriptive and Discriminative
    Classification. SCIA 2011.
    """

    junk_pids = frozenset(range(201, 750))

    def __init__(self, root: str, split: int = 0) -> None:
        check_split("prid", split, 10)
        cameras = []
        for camid, (name, count) in enumerate({"cam_a": 200, "cam_b": 749}.items()):
            folder = Path(root) / "prid2011" / "prid_2011" / "single_shot" / name
            images = parse_names(find_images(folder, "*.png", source=_SOURCE), r"^person_(\d+)")
            # cam_a also has people 201 to 385, who are not those of cam_b with that number.
            camera = {pid: (path, pid, camid, 0) for path, pid in images if pid <= count}
            if len(camera) != count:
                raise FileNotFoundError(f"{folder} has {len(camera)} of the people 1 to {count}. {_SOURCE}")
            cameras.append(camera)

        generator = random.Random(OLD_DEFAULT_SEED)
        for _ in range(split + 1):
            training = generator.sample(range(1, 201), 100)
        self.train = [camera[pid] for pid in sorted(training) for camera in cameras]
        self.query, self.gallery = ([item for pid, item in camera.items() if pid not in training] for camera in cameras)
