"""``dataset.yaml``: the :class:`DatasetSpec` columns and its own validators
(``remedi_data.format.spec``, ``BENCHMARK_DATA_FORMAT.md`` §4.3).

Only the custom validators are exercised; ``extra="forbid"``, ``Literal`` and
``min_length`` fields are pydantic's to enforce.
"""

from __future__ import annotations

import pydantic
import pytest

from remedi_data.format import (
    DatasetSpec,
    EvalMetric,
    EvaluationSpec,
    LabelColumn,
    TaskType,
    metrics_with_headline,
)
from testing import make_bundle_spec

IDENTITY_COLUMNS = ["stereoisomer_id", "molecule_id", "enantiomer_of"]
SMILES_COLUMNS = ["isomeric_smiles", "nonisomeric_smiles"]
CHARGE_COLUMNS = ["total_charge", "multiplicity"]


@pytest.mark.parametrize(
    "smiles, geometry_origin, expected",
    [
        (False, None, IDENTITY_COLUMNS),
        (True, None, IDENTITY_COLUMNS + SMILES_COLUMNS),
        (False, "source", ["structure_id", *IDENTITY_COLUMNS, *CHARGE_COLUMNS]),
        (
            True,
            "etkdg_mmff",
            ["structure_id", *IDENTITY_COLUMNS, *SMILES_COLUMNS, *CHARGE_COLUMNS],
        ),
    ],
)
def test_fixed_columns_depend_on_smiles_and_on_the_kind(
    smiles: bool, geometry_origin: str | None, expected: list[str]
) -> None:
    spec = DatasetSpec.model_validate(
        {
            "dataset_id": "x",
            "smiles": smiles,
            "geometry_origin": geometry_origin,
            "source_kind": "synthetic",
        }
    )
    assert spec.fixed_columns() == expected
    assert spec.has_structures is (geometry_origin is not None)


def test_expected_columns_is_the_declared_order() -> None:
    spec = DatasetSpec(
        dataset_id="ordered",
        smiles=True,
        labels=[LabelColumn(name="rs", task_type=TaskType.classification)],
        extra_columns=["n_chiral", "csd_code"],
        evaluation=EvaluationSpec(
            metrics=[EvalMetric.auroc],
            split_columns=["split", "split__scaffold_s0"],
            default_split="split__scaffold_s0",
            split_group="molecule_id",
        ),
        source_kind="synthetic",
    )
    assert spec.expected_columns() == [
        *IDENTITY_COLUMNS,
        *SMILES_COLUMNS,
        "rs",
        "split",
        "split__scaffold_s0",
        "n_chiral",
        "csd_code",
    ]
    assert spec.with_structures("etkdg_mmff").expected_columns()[:1] == ["structure_id"]
    corpus = make_bundle_spec(evaluation=False)
    assert corpus.split_columns() == []
    assert "split" not in corpus.expected_columns()


def test_with_structures_turns_a_bundle_spec_into_a_validated_dataset_spec() -> None:
    bundle_spec = make_bundle_spec()
    dataset_spec = bundle_spec.with_structures("etkdg_mmff")
    assert dataset_spec.geometry_origin == "etkdg_mmff"
    assert dataset_spec.has_structures
    assert bundle_spec.geometry_origin is None  # a copy, not a mutation
    # ``total_charge`` is only a fixed column on a dataset: a valid bundle
    # extra column, but one that cannot become a dataset.
    clashing = DatasetSpec.model_validate(
        {**bundle_spec.model_dump(), "extra_columns": ["total_charge"]}
    )
    with pytest.raises(ValueError, match="total_charge"):
        clashing.with_structures("etkdg_mmff")


DECLARED_TWICE = "declared more than once"


@pytest.mark.parametrize(
    "update, message",
    [
        pytest.param(
            {"labels": [{"name": "y", "task_type": "regression"}] * 2},
            r"label names \[.y.\] occur more than once",
            id="duplicate-labels",
        ),
        pytest.param(
            {"labels": [{"name": "molecule_id", "task_type": "regression"}]},
            DECLARED_TWICE,
            id="label-is-a-fixed-column",
        ),
        pytest.param(
            {"labels": [{"name": "isomeric_smiles", "task_type": "regression"}]},
            DECLARED_TWICE,
            id="label-is-a-smiles-column",
        ),
        pytest.param(
            {"extra_columns": ["logp"]}, DECLARED_TWICE, id="extra-is-a-label"
        ),
        pytest.param(
            {"extra_columns": ["split"]}, DECLARED_TWICE, id="extra-is-a-split"
        ),
        pytest.param(
            {"extra_columns": ["weight", "weight"]}, DECLARED_TWICE, id="extra-twice"
        ),
        # ``total_charge`` is a fixed column on a dataset only
        pytest.param(
            {"geometry_origin": "source", "extra_columns": ["total_charge"]},
            DECLARED_TWICE,
            id="extra-is-a-charge-column",
        ),
        pytest.param(
            {"labels": []}, "needs at least one label", id="evaluation-without-labels"
        ),
    ],
)
def test_spec_validators_refuse(update: dict, message: str) -> None:
    document = make_bundle_spec().model_dump(mode="json")
    with pytest.raises(pydantic.ValidationError, match=message):
        DatasetSpec.model_validate({**document, **update})


@pytest.mark.parametrize(
    "update, message",
    [
        pytest.param(
            {"split_columns": ["split__a"]},
            "default_split 'split' is not one of",
            id="default-split-absent",
        ),
        pytest.param(
            {"split_columns": ["split", "folds"]},
            "'folds' must be named",
            id="bad-split-column-name",
        ),
        pytest.param(
            {"split_columns": ["split", "split__"]},
            "'split__' must be named",
            id="empty-variant",
        ),
    ],
)
def test_evaluation_validators_refuse(update: dict, message: str) -> None:
    document = {
        "metrics": ["MAE"],
        "split_columns": ["split"],
        "default_split": "split",
        "split_group": "molecule_id",
    }
    with pytest.raises(pydantic.ValidationError, match=message):
        EvaluationSpec.model_validate({**document, **update})


@pytest.mark.parametrize(
    "fields, message",
    [
        pytest.param(
            {"task_type": "multiclass"}, "must declare n_classes", id="no-n-classes"
        ),
        pytest.param(
            {"task_type": "multiclass", "n_classes": 1},
            "at least 2",
            id="one-class",
        ),
        pytest.param(
            {"task_type": "regression", "n_classes": 3},
            "must not declare n_classes",
            id="n-classes-on-regression",
        ),
        pytest.param(
            {"task_type": "multiclass", "n_classes": 3, "class_names": ["a", "b"]},
            "one name per class",
            id="class-names-count",
        ),
        pytest.param(
            {"task_type": "regression", "class_names": ["low", "high"]},
            "must not declare class_names",
            id="class-names-on-regression",
        ),
    ],
)
def test_label_column_validators_refuse(fields: dict, message: str) -> None:
    with pytest.raises(pydantic.ValidationError, match=message):
        LabelColumn.model_validate({"name": "label", **fields})


def test_metrics_with_headline_puts_the_headline_first_without_repeats() -> None:
    assert metrics_with_headline(EvalMetric.rmse, TaskType.regression) == [
        EvalMetric.rmse,
        EvalMetric.mae,
        EvalMetric.spearman,
        EvalMetric.r2,
    ]
    assert metrics_with_headline(EvalMetric.balanced_accuracy, TaskType.multiclass) == [
        EvalMetric.balanced_accuracy
    ]
