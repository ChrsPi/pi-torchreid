"""The base class of every dataset."""

from collections.abc import Sequence
import glob
import os
from pathlib import Path

from pi_torchreid.evaluation.scoring import cmc_and_map
from pi_torchreid.types import DistanceFunction, EmbeddingSet, Item

__all__ = ["Dataset", "find_images"]


class Dataset:
    """Lists of images with their labels, and the way they are scored.

    A subclass is built as ``(root, **options)``, the first by position. ``root`` is the
    folder that holds all datasets. It sets ``train``, ``query`` and ``gallery``, lists of
    ``(path, pid, camid, dsetid)``, and leaves out those it does not have.

    Labels are any whole numbers; the library renumbers them for training. Within one
    dataset, a number must mean the same thing in all three lists:

    - ``pid`` is one individual, whatever its ``dsetid``. If the training and test images
      were numbered separately, add an offset to one of them.
    - ``camid`` is one camera. Use 0 if there are no camera labels, together with
      ``ignore_same_camera = False``.
    - ``dsetid`` is the source of the image, for datasets collected from several. Use 0
      otherwise.

    The order of each list must not depend on the file system, because it decides which
    images form a batch. :func:`~pi_torchreid.datasets.base.find_images` sorts.

    Every construction with the same options must give the same lists: a dataset is built
    separately for training, for testing and for resuming a run. A random split should
    therefore come from a generator of its own with a fixed seed, such as
    ``random.Random(0)``. The library also seeds the global generators for each construction,
    but nobody else who builds the dataset does.
    """

    train: Sequence[Item] = ()
    query: Sequence[Item] = ()
    gallery: Sequence[Item] = ()

    #: Skip gallery images of the query's individual from the query's own camera.
    ignore_same_camera: bool = True
    #: There is nothing to test on. Without this, empty query and gallery lists are an error.
    train_only: bool = False
    #: Labels of gallery images that show nobody in particular, such as background. They
    #: stay in the gallery, where they can be wrong matches, and are never trained on.
    junk_pids: frozenset[int] = frozenset()

    def all_images(self) -> list[Item]:
        """Returns what the ``all_images`` option trains on: each image once, without junk.

        Override it if there are images outside the three lists, such as a validation set.
        """
        images = dict.fromkeys(map(tuple, (*self.train, *self.query, *self.gallery)))
        return [image for image in images if image[1] not in self.junk_pids]

    def evaluate(self, query: EmbeddingSet, gallery: EmbeddingSet, distance: DistanceFunction) -> dict[str, float]:
        """Scores the embeddings of ``self.query`` and ``self.gallery``, which are in the same order.

        Override it for another protocol. ``distance`` applies the metric and re-ranking of
        the config to any subsets. Re-ranking also uses the images it is given to judge one
        another, so compare each query with its whole gallery in one call, not in pieces.

        Returns:
            Metric name -> value, where rates such as accuracy are between 0 and 1.
        """
        return cmc_and_map(distance(query, gallery), query, gallery, ignore_same_camera=self.ignore_same_camera)


def find_images(folder: str | Path, pattern: str = "*.jpg", *, source: str) -> list[Path]:
    """Returns the images in ``folder`` that match a glob pattern, sorted.

    Hidden files are left out, such as the ``._name.jpg`` that macOS adds to archives.

    Args:
        source: which files are expected and where to get them, for the error message if
            there are none.
    """
    # Unlike Path.glob, this skips hidden files. The key gives the same order on Windows.
    names = sorted(glob.glob(pattern, root_dir=folder), key=lambda name: name.replace(os.sep, "/"))
    if not names:
        raise FileNotFoundError(f"There is no {pattern} in {folder}. {source}")
    return [Path(folder, name) for name in names]
