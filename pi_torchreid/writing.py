"""Replacing the files of a run without ever leaving half of one."""

from collections.abc import Callable
import contextlib
import os
from pathlib import Path
import shutil
import tempfile
import time

from safetensors import SafetensorError

__all__ = ["replace_file"]

_ABANDONED_AFTER = 3600  # seconds without a write after which an unfinished save counts as killed


def replace_file(path: str | Path, write: Callable[[Path], None]) -> None:
    """Replaces ``path`` with what ``write`` puts at the path it is given.

    This happens only once the new file is complete and on disk. Until then, and after any
    error, the previous file is unchanged.

    Raises:
        OSError: if the file could not be written completely.
    """
    path = Path(path).resolve()  # replaces the file behind a symbolic link, not the link
    path.parent.mkdir(parents=True, exist_ok=True)
    _remove_abandoned(path)
    # A folder, because safetensors writes to a randomly named file beside the one it is
    # given. One per save, so that two runs saving to the same path cannot mix their files.
    folder = Path(tempfile.mkdtemp(prefix=f"{path.name}.tmp-", dir=path.parent))
    try:
        temporary = folder / path.name
        # safetensors makes files that only their owner can read, so note the usual mode.
        temporary.touch()
        mode = temporary.stat().st_mode
        write(temporary)
        temporary.chmod(mode)
        with open(temporary, "rb+") as file:
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except (OSError, RuntimeError, SafetensorError) as error:  # PyTorch reports a full disk as a RuntimeError
        previous = ". The file that was there before is unchanged" if path.exists() else ""
        raise OSError(f"{path} could not be written completely; is the disk full? {error}{previous}") from error
    finally:
        shutil.rmtree(folder)


def _remove_abandoned(path: Path) -> None:
    """Removes what killed saves to ``path`` left, but nothing that may still be written."""
    for folder in path.parent.iterdir():
        if folder.name.startswith(f"{path.name}.tmp-"):
            with contextlib.suppress(FileNotFoundError):  # another run finished or removed it
                if time.time() - max(file.stat().st_mtime for file in (folder, *folder.iterdir())) > _ABANDONED_AFTER:
                    shutil.rmtree(folder)
