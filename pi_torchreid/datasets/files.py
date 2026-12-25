"""What the built-in datasets share: options, file names, archives and random splits."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import gzip
import logging
import lzma
from pathlib import Path
import re
import tarfile
import tempfile
from typing import Any
import zipfile
import zlib

__all__ = [
    "GUIDE",
    "OLD_DEFAULT_SEED",
    "check_flag",
    "check_split",
    "download",
    "extract_dataset",
    "fill_at_once",
    "parse_names",
]

logger = logging.getLogger(__name__)

GUIDE = "See https://github.com/ChrsPi/pi-torchreid/blob/main/docs/datasets.md for where to get it."

# Random splits are those that torchreid made when it prepared a dataset in a run with its
# default seed, for files in sorted order.
OLD_DEFAULT_SEED = 1


def check_split(dataset: str, split: Any, count: int) -> int:
    """Returns ``split`` if it is a whole number from 0 to ``count - 1``."""
    if isinstance(split, bool) or not isinstance(split, int) or not 0 <= split < count:
        expected = "only split 0" if count == 1 else f"splits 0 to {count - 1}"
        raise ValueError(f"{dataset} has {expected}, got split {split!r}")
    return split


def check_flag(dataset: str, option: str, value: Any) -> bool:
    """Returns ``value`` if it is a boolean. Text such as "detected" would count as true."""
    if not isinstance(value, bool):
        raise ValueError(f"{dataset}: {option} must be true or false, got {value!r}")
    return value


def parse_names(paths: Iterable[Path], pattern: str) -> list[tuple]:
    """Returns ``(path, *numbers)`` per image, with the numbers in the groups of ``pattern``.

    Only the file name is searched. One without a match is an error, because a label that is
    silently missing or wrong would go unnoticed.
    """
    regex = re.compile(pattern)
    images = []
    for path in paths:
        match = regex.search(path.name)
        if match is None:
            raise ValueError(f"{path} does not have the name of an image of this dataset, which matches {pattern}")
        images.append((str(path), *map(int, match.groups())))
    return images


@contextmanager
def fill_at_once(folder: Path) -> Iterator[Path]:
    """Yields a new folder that becomes ``folder`` when the block ends without an error.

    A half-filled folder is therefore never taken for a complete one, and interrupted work
    is done again at the next start.
    """
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="unfinished-") as temporary:
        unfinished = Path(temporary) / folder.name
        unfinished.mkdir()
        yield unfinished
        try:
            unfinished.rename(folder)
        except OSError:
            if not folder.is_dir():  # otherwise another process was faster
                raise


def extract_dataset(
    folder: Path, archive_name: str, *, url: str | None = None, source: str, inner_folder: bool = True
) -> None:
    """Makes sure that ``folder`` exists, if need be from the archive beside it.

    If the archive is missing too, it is downloaded from ``url``. It is kept after that.

    Args:
        url: see :func:`download`.
        source: which files are expected where, and where to get them, for error messages.
        inner_folder: the archive holds a folder of the same name, and anything else in it is
            dropped. Otherwise everything in it goes into ``folder``.
    """
    if folder.is_dir():
        return
    archive = folder.parent / archive_name
    if not archive.is_file():
        if url is None:
            raise FileNotFoundError(f"There is neither {folder} nor {archive}. {source}")
        download(url, archive, source)

    logger.info("Extracting %s", archive)
    with fill_at_once(folder) as unfinished:
        try:
            _extract(archive, unfinished.parent if inner_folder else unfinished)
        except (zipfile.BadZipFile, tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError) as error:
            retry = "Delete it to download it again, or replace it." if url else "Replace it."
            raise ValueError(f"{archive} is damaged or unsafe: {error}. {retry}") from error
        if not any(unfinished.iterdir()):
            raise ValueError(f"{archive} has no files in a folder {folder.name}. {source}")


def _extract(archive: Path, folder: Path) -> None:
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as file:
            file.extractall(folder)  # drops ".." and absolute paths itself
        return
    if not hasattr(tarfile, "data_filter"):  # early releases of Python 3.11
        raise RuntimeError(f"This version of Python cannot extract {archive} safely. Update it, or extract it yourself")
    with tarfile.open(archive) as file:
        file.extractall(folder, filter="data")


def download(url: str, file: Path, source: str) -> None:
    """Downloads an archive, or a table in the format xz. ``file`` appears only once it is complete.

    Args:
        url: a file on Google Drive or another server with HTTPS. With plain HTTP, anybody on the
            way could send another file.
        source: see :func:`extract_dataset`.
    """
    logger.info("Downloading %s to %s", url, file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=file.parent, prefix="unfinished-") as temporary:
        unfinished = Path(temporary) / file.name
        try:
            import gdown

            gdown.download(url, str(unfinished), quiet=False)
            # A server that lost the file often answers with a web page.
            if file.suffix == ".xz":
                with lzma.open(unfinished) as table:
                    while table.read(1 << 20):
                        pass
            elif not zipfile.is_zipfile(unfinished) and not tarfile.is_tarfile(unfinished):
                raise ValueError("what the server sent is not an archive")
        except Exception as error:
            raise FileNotFoundError(
                f"There is no {file}, and downloading it from {url} failed: {error or type(error).__name__}. {source}"
            ) from error
        unfinished.replace(file)
