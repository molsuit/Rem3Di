"""The supervised units of a benchmark, their folds, loss and predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from remedi.finetuning.tasks import (
    MULTILABEL_UNIT_NAME,
    UnitObjective,
    supervised_units,
    unit_folds,
)
from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_eval.protocol import Benchmark, load_benchmark
from testing import ACHIRAL_TEN_SMILES, write_small_dataset

N_ROWS = len(ACHIRAL_TEN_SMILES)
SPLIT = ["train"] * 6 + ["valid"] * 2 + ["test"] * 2


def _benchmark(
    tmp_path: Path,
    task_type: TaskType,
    metric: EvalMetric,
    targets: np.ndarray,
    names: list[str],
    **label_options,
) -> Benchmark:
    return load_benchmark(
        write_small_dataset(
            tmp_path,
            dataset_id="toy",
            labels=[
                LabelColumn(name=name, task_type=task_type, **label_options)
                for name in names
            ],
            metrics=[metric],
            targets=targets,
            splits={"split": SPLIT},
        )
    )


def test_a_regression_benchmark_has_one_standardised_unit_per_column(
    tmp_path: Path,
) -> None:
    targets = np.column_stack(
        [np.linspace(0.0, 9.0, N_ROWS), np.linspace(5.0, -4.0, N_ROWS)]
    )
    targets[1, 0] = np.nan  # train
    targets[6, 0] = np.nan  # valid
    benchmark = _benchmark(
        tmp_path, TaskType.regression, EvalMetric.mae, targets, ["first", "second"]
    )

    units = supervised_units(benchmark)
    assert [unit.name for unit in units] == ["first", "second"]
    assert [unit.column_indices for unit in units] == [(0,), (1,)]
    assert all(unit.output_width == 1 for unit in units)

    partition = benchmark.partition("split")
    folds = unit_folds(benchmark, units[0], partition)
    # The folds hold only labelled structures; predictions cover every one.
    assert folds.train.tolist() == [0, 2, 3, 4, 5]
    assert folds.valid.tolist() == [7]
    assert folds.predicted.tolist() == [6, 7, 8, 9]
    assert unit_folds(benchmark, units[1], partition).train.tolist() == list(range(6))

    objective = UnitObjective(benchmark, units[0], folds.train)
    train_targets = targets[folds.train, 0]
    mean, deviation = train_targets.mean(), train_targets.std()
    assert float(objective.target_mean) == pytest.approx(mean)
    assert float(objective.target_standard_deviation) == pytest.approx(deviation)

    structure_ids = torch.tensor([0, 1, 2])
    outputs = torch.tensor([[0.5], [100.0], [-0.25]])
    loss_sum, count = objective.loss_terms(outputs, structure_ids)
    standardised = (targets[[0, 2], 0] - mean) / deviation
    assert int(count) == 2  # structure 1 has no label and adds nothing
    assert float(loss_sum) == pytest.approx(
        (0.5 - standardised[0]) ** 2 + (-0.25 - standardised[1]) ** 2, rel=1e-5
    )
    # A perfect standardised output predicts the target on its own scale.
    perfect = torch.tensor(standardised, dtype=torch.float32)[:, None]
    np.testing.assert_allclose(
        objective.predictions(perfect)[:, 0], targets[[0, 2], 0], atol=1e-5
    )


def test_constant_regression_targets_and_unlabelled_folds_are_refused(
    tmp_path: Path,
) -> None:
    targets = np.linspace(0.0, 9.0, N_ROWS)[:, None]
    targets[:6, 0] = 3.0
    benchmark = _benchmark(
        tmp_path / "constant", TaskType.regression, EvalMetric.mae, targets, ["y"]
    )
    (unit,) = supervised_units(benchmark)
    with pytest.raises(ValueError, match="constant"):
        UnitObjective(benchmark, unit, benchmark.partition("split").train)

    targets = np.linspace(0.0, 9.0, N_ROWS)[:, None]
    targets[6:8, 0] = np.nan
    benchmark = _benchmark(
        tmp_path / "unlabelled", TaskType.regression, EvalMetric.mae, targets, ["y"]
    )
    (unit,) = supervised_units(benchmark)
    with pytest.raises(ValueError, match="in the valid fold"):
        unit_folds(benchmark, unit, benchmark.partition("split"))


def test_independent_binary_labels_are_one_unit_each(tmp_path: Path) -> None:
    targets = np.column_stack([np.arange(N_ROWS) % 2, (np.arange(N_ROWS) // 2) % 2])
    benchmark = _benchmark(
        tmp_path,
        TaskType.classification,
        EvalMetric.auroc,
        targets.astype(float),
        ["a", "b"],
    )
    assert benchmark.task_kind == "binary"
    units = supervised_units(benchmark)
    assert [unit.prediction_columns for unit in units] == [("a",), ("b",)]

    objective = UnitObjective(benchmark, units[1], np.arange(6))
    outputs = torch.tensor([[2.0], [-1.0]])
    structure_ids = torch.tensor([2, 4])  # labels 1 and 0
    loss_sum, count = objective.loss_terms(outputs, structure_ids)
    expected = F.binary_cross_entropy_with_logits(
        outputs, torch.tensor([[1.0], [0.0]]), reduction="sum"
    )
    assert int(count) == 2 and float(loss_sum) == pytest.approx(float(expected))
    torch.testing.assert_close(objective.predictions(outputs), torch.sigmoid(outputs))


def test_a_multilabel_benchmark_is_one_unit_with_a_masked_loss(tmp_path: Path) -> None:
    targets = np.column_stack(
        [np.arange(N_ROWS) % 2, (np.arange(N_ROWS) // 2) % 2, np.ones(N_ROWS)]
    ).astype(float)
    targets[0, 1] = np.nan
    targets[3, :] = np.nan  # no label at all: in no fold of the fit
    benchmark = _benchmark(
        tmp_path,
        TaskType.classification,
        EvalMetric.macro_auroc,
        targets,
        ["a", "b", "c"],
    )
    assert benchmark.task_kind == "multilabel"
    (unit,) = supervised_units(benchmark)
    assert unit.name == MULTILABEL_UNIT_NAME
    assert unit.output_width == 3 and unit.prediction_columns == ("a", "b", "c")

    folds = unit_folds(benchmark, unit, benchmark.partition("split"))
    assert folds.train.tolist() == [0, 1, 2, 4, 5]

    objective = UnitObjective(benchmark, unit, folds.train)
    outputs = torch.tensor([[0.3, 5.0, -0.2], [1.0, 0.5, 2.0]])
    loss_sum, count = objective.loss_terms(outputs, torch.tensor([0, 1]))
    present = torch.tensor([[True, False, True], [True, True, True]])
    labels = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    expected = F.binary_cross_entropy_with_logits(outputs, labels, reduction="none")
    assert int(count) == 5
    assert float(loss_sum) == pytest.approx(float(expected[present].sum()), rel=1e-6)
    # A missing label gives no gradient to its output.
    outputs.requires_grad_(True)
    objective.loss_terms(outputs, torch.tensor([0, 1]))[0].backward()
    assert outputs.grad is not None and float(outputs.grad[0, 1]) == 0.0


def test_a_multiclass_benchmark_predicts_class_probabilities(tmp_path: Path) -> None:
    targets = (np.arange(N_ROWS) % 3).astype(float)[:, None]
    benchmark = _benchmark(
        tmp_path,
        TaskType.multiclass,
        EvalMetric.balanced_accuracy,
        targets,
        ["kind"],
        n_classes=3,
        class_names=["low", "middle", "high"],
    )
    (unit,) = supervised_units(benchmark)
    assert unit.kind == "multiclass" and unit.output_width == 3
    assert unit.prediction_columns == ("low", "middle", "high")

    objective = UnitObjective(benchmark, unit, np.arange(6))
    outputs = torch.tensor([[2.0, 0.0, -1.0], [0.1, 0.2, 0.3]])
    loss_sum, count = objective.loss_terms(outputs, torch.tensor([0, 2]))
    expected = F.cross_entropy(outputs, torch.tensor([0, 2]), reduction="sum")
    assert int(count) == 2 and float(loss_sum) == pytest.approx(float(expected))
    probabilities = objective.predictions(outputs)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(2))
