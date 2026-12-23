"""VeRi-CARLA, simulated vehicles."""

import logging
from pathlib import Path
import re

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE
from pi_torchreid.registry import DATASETS

__all__ = ["VeRiCARLA"]

logger = logging.getLogger(__name__)

_SOURCE = (
    "VeRi-CARLA is expected in image_train, image_query and image_gallery, directly in the folder of all datasets. "
    f"{GUIDE}"
)
_NAME = re.compile(r"(\d{8})\d{6}_(\d+)_(\d+)\.jpg")
# Training and test vehicles are both numbered from 0.
_TEST_PID_OFFSET = 10_000


@DATASETS.register("veri_carla")
class VeRiCARLA(Dataset):
    """VeRi-CARLA, simulated vehicles.

    Read from ``image_train``, ``image_query`` and ``image_gallery``, directly under
    ``root``. Names are the time, frame and vehicle, as in ``20220710050044_3_44.jpg``;
    others are skipped with one warning.

    Test vehicles are numbered separately, with numbers that also occur in training, so they
    get an offset. There are no camera labels. As in torchreid, each date gives two
    cameras, for even and odd frames, with the dates of all three folders in order.

    600 training and 50 test vehicles; 50949 training, 424 query and 3823 gallery images.

    Reference: https://github.com/sekilab/VehicleReIdentificationDataset
    """

    def __init__(self, root: str) -> None:
        parts, skipped = [], []
        for name in ("image_train", "image_query", "image_gallery"):
            images = []
            for path in find_images(Path(root) / name, source=_SOURCE):
                match = _NAME.fullmatch(path.name)
                if match is None:
                    skipped.append(path)
                else:
                    images.append((str(path), match[1], int(match[2]), int(match[3])))
            parts.append(images)
        if skipped:
            logger.warning(
                "Skipped %d files whose names are not time_frame_vehicle, such as %s", len(skipped), skipped[0]
            )

        dates = sorted({date for images in parts for _, date, _, _ in images})
        first_camera = {date: 2 * number for number, date in enumerate(dates)}
        self.train, self.query, self.gallery = (
            [(path, pid + offset, first_camera[date] + frame % 2, 0) for path, date, frame, pid in images]
            for images, offset in zip(parts, (0, _TEST_PID_OFFSET, _TEST_PID_OFFSET), strict=True)
        )
