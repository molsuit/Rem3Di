"""The per-label transforms declared in ``dataset.yaml``: their yaml form, what they
do to the values and which labels may carry them."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from remedi_data.format import (
    DatasetSpec,
    IdentityLabelTransform,
    LabelColumn,
    Log10LabelTransform,
    TaskType,
)

LOG10 = Log10LabelTransform()


def _spec(labels: list[LabelColumn]) -> DatasetSpec:
    return DatasetSpec(dataset_id="toy", labels=labels, source_kind="test")


@pytest.mark.parametrize(
    ("transform_yaml", "dumped_transform"),
    [
        # The identity default is left out of the dump, given or not.
        ("", None),
        ("transform:\n  kind: identity\n", None),
        # A minimal log10 gets the competition defaults, written out in full.
        (
            "transform:\n  kind: log10\n",
            {"kind": "log10", "clip_minimum": 0.0, "offset": 1.0},
        ),
        (
            "transform: {kind: log10, clip_minimum: 0.5, offset: 2.0}\n",
            {"kind": "log10", "clip_minimum": 0.5, "offset": 2.0},
        ),
    ],
    ids=["default", "explicit_identity", "log10_defaults", "log10_explicit"],
)
def test_transform_yaml_round_trip(
    transform_yaml: str, dumped_transform: dict | None
) -> None:
    raw = yaml.safe_load("name: y\ntask_type: regression\n" + transform_yaml)
    spec = _spec([LabelColumn.model_validate(raw)])
    dumped = yaml.safe_load(
        yaml.safe_dump(spec.model_dump(mode="json", exclude_none=True))
    )
    expected = {"name": "y", "task_type": "regression"}
    if dumped_transform is not None:
        expected["transform"] = dumped_transform
    assert dumped["labels"] == [expected]
    assert DatasetSpec.model_validate(dumped) == spec


@pytest.mark.parametrize(
    ("transform", "expected"),
    [
        # Negatives clip to zero, NaN (a missing label) stays NaN.
        (LOG10, [0.0, 0.0, 1.0, 2.0, np.nan]),
        (IdentityLabelTransform(), [-5.0, 0.0, 9.0, 99.0, np.nan]),
    ],
)
def test_transform_apply(
    transform: IdentityLabelTransform | Log10LabelTransform, expected: list[float]
) -> None:
    values = np.array([-5.0, 0.0, 9.0, 99.0, np.nan])
    np.testing.assert_allclose(transform.apply(values), expected, equal_nan=True)


@pytest.mark.parametrize("task_type", [TaskType.classification, TaskType.multiclass])
def test_log10_rejected_on_non_regression_label(task_type: TaskType) -> None:
    n_classes = 3 if task_type is TaskType.multiclass else None
    with pytest.raises(ValidationError, match="only allowed on regression"):
        LabelColumn(name="y", task_type=task_type, transform=LOG10, n_classes=n_classes)


@pytest.mark.parametrize(
    ("clip_minimum", "offset"), [(0.0, 0.0), (-1.0, 1.0), (-2.0, 0.5)]
)
def test_log10_rejects_non_positive_argument(
    clip_minimum: float, offset: float
) -> None:
    with pytest.raises(ValidationError, match="clip_minimum \\+ offset > 0"):
        Log10LabelTransform(clip_minimum=clip_minimum, offset=offset)
