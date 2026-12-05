"""Downloads with progress reporting and optional SHA-256 verification.

The copy itself is fsspec's ``get_file``, which streams each protocol (S3, HTTP, local) its own way
and reports progress through a callback. drevalpy adds the progress bar, the staging through a
``.part`` file, so the destination appears only complete and verified, and the hash check.
"""

from __future__ import annotations

import hashlib
import logging
import os

from fsspec.callbacks import Callback
from rich.progress import DownloadColumn, Progress, TimeRemainingColumn, TransferSpeedColumn
from upath import UPath as Path

from drevalpy.errors import InvalidInputError

logger = logging.getLogger(__name__)

_hash_cache: dict[tuple[str, int, int], str] = {}


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of *path*, cached by ``(path, size, mtime_ns)``.

    :param path: Local file to hash.
    :returns: Lowercase hex digest.
    """
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    cached = _hash_cache.get(key)
    if cached is None:
        with path.open("rb") as handle:
            cached = _hash_cache[key] = hashlib.file_digest(handle, "sha256").hexdigest()
    return cached


def cached_file_matches(local_path: Path, sha256: str) -> bool:
    """Return whether *local_path* matches *sha256*; delete it when it does not.

    :param local_path: Cache path of the file.
    :param sha256: Pinned hex digest, in either case.
    :returns: ``True`` if the cached file can be reused, ``False`` if it must be downloaded.
    """
    if not local_path.is_file():
        logger.debug("Cache miss at %s", local_path)
        return False
    if file_sha256(local_path) == sha256.lower():
        logger.debug("Cached file %s matches pinned SHA-256", local_path)
        return True
    logger.warning("Cached file at %s does not match the pinned sha256, removing and re-downloading.", local_path)
    local_path.unlink()
    return False


def download_file(remote: Path, local_path: Path, label: str, *, sha256: str | None = None) -> Path:
    """Download *remote* to *local_path*, replacing any file there, and optionally verify its SHA-256.

    The file is written to a ``.part`` file beside *local_path* and moved into place once it is
    complete and matches *sha256*, so *local_path* never holds a partial or unverified download.
    Errors of the transfer, such as ``FileNotFoundError`` for a missing *remote*, propagate.

    :param remote: Remote source path (any fsspec-compatible protocol).
    :param local_path: Destination path on the local filesystem.
    :param label: Human-readable name shown in the progress bar and error message.
    :param sha256: Pinned hex digest to verify against, or ``None`` to skip verification.
    :returns: The local destination path.
    :raises InvalidInputError: If the downloaded file does not match *sha256*; the file is deleted.
    """
    local_path.parent.mkdir(parents=True, exist_ok=True)
    partial = local_path.with_name(f"{local_path.name}.{os.getpid()}.part")
    logger.debug("Downloading %s from %s to %s", label, remote, local_path)
    try:
        with _progress() as progress:
            task = progress.add_task(f"Downloading {label}", total=None)
            callback = Callback(
                hooks={"progress": lambda size, value: progress.update(task, total=size, completed=value)}
            )
            remote.fs.get_file(remote.path, partial.path, callback=callback)
        if sha256 is not None:
            actual = file_sha256(partial)
            if actual != sha256.lower():
                logger.error("SHA-256 mismatch for %s downloaded from %s", label, remote)
                raise InvalidInputError(
                    f"The file downloaded for {label!r} from {remote} does not match the pinned sha256: "
                    f"expected {sha256.lower()}, got {actual}. The file was deleted."
                )
            logger.debug("Verified SHA-256 for %s", label)
        os.replace(partial, local_path)
    finally:
        partial.unlink(missing_ok=True)
    return local_path


def _progress() -> Progress:
    """Build a progress bar with transfer size, speed and ETA columns."""
    return Progress(
        *Progress.get_default_columns(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
    )
