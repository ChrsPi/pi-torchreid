"""CUHK03, people seen by pairs of cameras."""

import logging
from pathlib import Path
from typing import Any

from PIL import Image
from scipy.io import loadmat

from pi_torchreid.datasets.base import Dataset, find_images
from pi_torchreid.datasets.files import GUIDE, check_flag, check_split, fill_at_once, parse_names
from pi_torchreid.evaluation.scoring import single_shot_cmc_and_map
from pi_torchreid.registry import DATASETS
from pi_torchreid.types import DistanceFunction, EmbeddingSet, Item

__all__ = ["CUHK03"]

logger = logging.getLogger(__name__)

_RETRY = "Delete that folder to extract the images again."
_SOURCE = (
    "CUHK03 is expected in cuhk03/, with cuhk03_release/cuhk-03.mat and, for the new protocol, "
    f"cuhk03_new_protocol_config_detected.mat and cuhk03_new_protocol_config_labeled.mat. {GUIDE}"
)


@DATASETS.register("cuhk03")
class CUHK03(Dataset):
    """CUHK03, people seen by pairs of cameras.

    Read from ``cuhk03/``: ``cuhk03_release/cuhk-03.mat``, and for the new protocol
    ``cuhk03_new_protocol_config_detected.mat`` and ``..._labeled.mat``. The images are
    extracted once to ``images_detected`` or ``images_labeled``. This and the classic splits
    need h5py, which the ``cuhk03`` extra installs.

    Args:
        labeled: use the boxes drawn by hand, not those of a detector.
        classic_split: use split 0 to 19 of the original release, with 100 test people whose
            images are both query and gallery. Otherwise use the new protocol of Zhong et
            al., with 767 training and 700 test people, whose only split is 0.

    The classic protocol overrides ``evaluate``: it averages random draws of one gallery
    image per person, see :func:`~pi_torchreid.evaluation.single_shot_cmc_and_map`.
    The new protocol is scored like other datasets.

    1467 people; 14097 detected or 14096 labelled images. With the new protocol, 7365 training,
    1400 query and 5332 gallery images are detected, and 7368, 1400 and 5328 labelled.

    References:
        - Li et al. DeepReID: Deep Filter Pairing Neural Network for Person
          Re-identification. CVPR 2014.
        - Zhong et al. Re-ranking Person Re-identification with k-reciprocal Encoding.
          CVPR 2017.
    """

    def __init__(self, root: str, labeled: bool = False, classic_split: bool = False, split: int = 0) -> None:
        check_flag("cuhk03", "labeled", labeled)
        self.classic_split = check_flag("cuhk03", "classic_split", classic_split)
        check_split("cuhk03", split, 20 if classic_split else 1)
        folder = Path(root) / "cuhk03"
        kind = "labeled" if labeled else "detected"
        release = folder / "cuhk03_release" / "cuhk-03.mat"
        config = folder / f"cuhk03_new_protocol_config_{kind}.mat"
        if not classic_split and not config.is_file():  # said before the images are extracted, which takes a while
            raise FileNotFoundError(f"There is no {config}. {_SOURCE}")
        images = folder / f"images_{kind}"
        if not images.is_dir():
            _extract_images(release, kind, images)

        # Names are camera pair, person of that pair, camera of the pair and image, all from 1.
        names = parse_names(find_images(images, "*.png", source=_SOURCE), r"^(\d)_(\d{3})_(\d)_\d+\.png$")
        if classic_split:
            test_people = _read_test_people(release, split)
            items = [(path, 1000 * pair + person, camera - 1, 0) for path, pair, person, camera in names]
            missing = test_people - {pid for _, pid, _, _ in items}
            if missing:
                raise FileNotFoundError(f"{len(missing)} test people have no images in {images}. {_RETRY}")
            self.train = [item for item in items if item[1] not in test_people]
            self.query = [item for item in items if item[1] in test_people]
            self.gallery = self.query
        else:
            cameras = {Path(path).name: (path, camera - 1) for path, _, _, camera in names}
            self.train, self.query, self.gallery = _read_new_protocol(config, cameras, images)

    def evaluate(self, query: EmbeddingSet, gallery: EmbeddingSet, distance: DistanceFunction) -> dict[str, float]:
        if self.classic_split:
            return single_shot_cmc_and_map(distance(query, gallery), query, gallery)
        return super().evaluate(query, gallery, distance)


def _open_release(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"There is no {path}. {_SOURCE}")
    try:
        import h5py
    except ImportError as error:
        raise ImportError(f"Reading {path} needs h5py: pip install 'pi-torchreid[cuhk03]'") from error
    return h5py.File(path, "r")


def _extract_images(release: Path, kind: str, folder: Path) -> None:
    logger.info("Extracting the %s images of %s to %s", kind, release, folder)
    with _open_release(release) as mat, fill_at_once(folder) as unfinished:
        # MATLAB stores arrays with the dimensions in reverse order.
        for pair, people in enumerate(mat[kind][0], 1):
            for person, images in enumerate(mat[people][:].T, 1):
                for number, reference in enumerate(images, 1):
                    image = mat[reference][:].T
                    if image.ndim == 3:  # not an empty cell: some people have fewer images
                        # Images 1 to 5 are from the first camera of the pair.
                        name = f"{pair}_{person:03d}_{1 if number <= 5 else 2}_{number:02d}.png"
                        Image.fromarray(image).save(unfinished / name)


def _read_test_people(release: Path, split: int) -> set[int]:
    with _open_release(release) as mat:
        people = mat[mat["testsets"][0][split]][:].T
        return {1000 * int(pair) + int(person) for pair, person in people}


def _read_new_protocol(config: Path, cameras: dict[str, tuple[str, int]], images: Path) -> list[list[Item]]:
    """``cameras`` maps the name of each image to its path and camera."""
    mat = loadmat(config)
    names = [str(cell[0]) for cell in mat["filelist"].flatten()]
    missing = [name for name in names if name not in cameras]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are missing from {images}, such as {missing[0]}. {_RETRY}")
    pids = mat["labels"].flatten().tolist()
    lists = []
    for part in ("train_idx", "query_idx", "gallery_idx"):
        positions = (mat[part].flatten().astype(int) - 1).tolist()
        lists.append([(cameras[names[i]][0], int(pids[i]), cameras[names[i]][1], 0) for i in positions])
    return lists
