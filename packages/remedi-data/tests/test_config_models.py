"""The shared config helpers (``remedi_data.config_models``)."""

from __future__ import annotations

import hashlib
import json

import pydantic
import pytest
from pydantic import ConfigDict

from remedi_data.config_models import (
    StrictModel,
    config_identity,
    payload_identity,
    require_file_name_parts,
    require_unique,
)


class _Strict(StrictModel):
    name: str
    size: int = 1


class _FrozenStrict(StrictModel):
    model_config = ConfigDict(frozen=True)

    name: str


def test_a_strict_model_refuses_unknown_keys() -> None:
    with pytest.raises(pydantic.ValidationError, match="nmae"):
        _Strict.model_validate({"nmae": "typo"})


def test_a_subclass_config_is_merged_with_the_strict_one() -> None:
    with pytest.raises(pydantic.ValidationError):
        _FrozenStrict.model_validate({"name": "a", "extra": 1})
    # Only a frozen model is hashable.
    assert hash(_FrozenStrict(name="a")) == hash(_FrozenStrict(name="a"))
    with pytest.raises(TypeError, match="unhashable"):
        hash(_Strict(name="a"))


def test_require_unique_names_every_repeated_name_sorted() -> None:
    require_unique("names", ["a", "b"])
    require_unique("names", [])
    with pytest.raises(ValueError, match=r"learner names \['a', 'c'\] occur"):
        require_unique("learner names", ["c", "a", "b", "a", "c"])


def test_config_identity_hashes_the_json_without_the_excluded_fields() -> None:
    config = _Strict(name="x", size=3)
    assert (
        config_identity(config) == hashlib.sha256(b'{"name":"x","size":3}').hexdigest()
    )
    assert config_identity(config, exclude={"size"}) == config_identity(
        _Strict(name="x", size=4), exclude={"size"}
    )


def test_payload_identity_does_not_depend_on_key_order() -> None:
    payload = {"b": [1, 2], "a": {"y": 1, "x": None}}
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert payload_identity(payload) == expected
    assert payload_identity({"a": {"x": None, "y": 1}, "b": [1, 2]}) == expected


def test_a_file_name_part_cannot_leave_its_directory() -> None:
    require_file_name_parts("names", ["split__seed1", "ecfp_1024", "a.b"])
    with pytest.raises(
        ValueError, match=r"learner names \['', '..', 'a/b', 'c\\\\d'\] cannot"
    ):
        require_file_name_parts("learner names", ["ok", "a/b", "..", "c\\d", ""])
