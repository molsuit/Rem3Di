"""What every config model of the workspace shares: a strict base, one uniqueness
check and the two identity hashes.

It lives in ``remedi_data``, the lowest layer, so ``remedi-eval``, ``remedi`` and
the preparers import it without a cycle.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Config base that rejects unknown keys, so a mistyped yaml key fails loudly.

    A subclass that needs more configuration sets its own ``model_config``;
    pydantic merges it with this one.
    """

    model_config = ConfigDict(extra="forbid")


def require_unique(kind: str, names: Iterable[str]) -> None:
    """Raise if a name occurs more than once.

    Raises:
        ValueError: naming ``kind`` and every repeated name, sorted.
    """
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        raise ValueError(f"{kind} {repeated} occur more than once; give each its own")


def require_file_name_parts(kind: str, names: Iterable[str]) -> None:
    """Raise if a name that becomes part of a file name could leave its directory:
    empty, ``.`` or ``..``, or holding a path separator.

    Raises:
        ValueError: naming ``kind`` and every such name, sorted.
    """
    unusable = sorted(
        name for name in names if name in {"", ".", ".."} or "/" in name or "\\" in name
    )
    if unusable:
        raise ValueError(
            f"{kind} {unusable} cannot be part of a file name: no path separator, "
            "and not empty, '.' or '..'"
        )


def config_identity(config: BaseModel, exclude: set[str] | None = None) -> str:
    """sha256 over the JSON of ``config`` without the fields in ``exclude``."""
    return hashlib.sha256(config.model_dump_json(exclude=exclude).encode()).hexdigest()


def payload_identity(payload: Mapping[str, Any]) -> str:
    """sha256 over ``payload`` as JSON with sorted keys."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
