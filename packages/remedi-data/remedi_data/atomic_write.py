"""Write a file so that a reader, or a job killed mid-write, never sees half of it."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path


def write_atomically(path: Path, write: Callable[[Path], object]) -> None:
    """Call ``write`` on a temporary file beside ``path`` and rename it over ``path``.

    The temporary file keeps ``path``'s suffixes, so writers that pick their
    format from the suffix (numpy's ``.npz``, matplotlib, gzip) see the real one,
    and a unique name, so concurrent writers do not collide. If ``write`` raises,
    the temporary file is removed and ``path`` keeps its previous content.
    ``path``'s directory is created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid.uuid4().hex}.{path.name}")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
