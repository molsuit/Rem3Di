"""The supervised units of a benchmark: what one fit is trained on, its loss
and the predictions it writes.

The units mirror the benchmark panel (``remedi_eval.benchmark.cells.predict_cell``),
so a fine-tuned row and a frozen row differ in the adaptation only:

=============  =====================  ===================  ==========================
task kind      units                  loss                 prediction
=============  =====================  ===================  ==========================
regression     one per target column  mean squared error   de-standardised value
                                      on standardised
                                      targets
binary         one per target column  binary               class-1 probability
                                      cross-entropy
multilabel     one over all columns   masked binary        class-1 probabilities
                                      cross-entropy
multiclass     one                    cross-entropy        class probabilities
=============  =====================  ===================  ==========================
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from remedi_eval.benchmark.metrics import class_display_names
from remedi_eval.protocol import Benchmark, Partition, TaskKind

#: The name of the one unit of a multilabel benchmark.
MULTILABEL_UNIT_NAME = "all_targets"
TARGET_MEAN = "target_mean"
TARGET_STANDARD_DEVIATION = "target_standard_deviation"


@dataclass(frozen=True)
class SupervisedUnit:
    """What one fit is trained on: some target columns of a benchmark."""

    #: Names the fit's files; unique within the benchmark.
    name: str
    kind: TaskKind
    #: The unit's columns in ``benchmark.target_columns``.
    column_indices: tuple[int, ...]
    target_columns: tuple[str, ...]
    #: Width of the head's output.
    output_width: int
    #: The columns of the predictions the unit writes.
    prediction_columns: tuple[str, ...]


def _file_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def supervised_units(benchmark: Benchmark) -> list[SupervisedUnit]:
    """The units of ``benchmark``, in the order of its target columns.

    Raises:
        ValueError: if two target columns give the same unit name, or a
            multiclass label has no class.
    """
    kind = benchmark.task_kind
    columns = benchmark.target_columns
    if kind == "multilabel":
        return [
            SupervisedUnit(
                name=MULTILABEL_UNIT_NAME,
                kind=kind,
                column_indices=tuple(range(len(columns))),
                target_columns=tuple(columns),
                output_width=len(columns),
                prediction_columns=tuple(columns),
            )
        ]
    if kind == "multiclass":
        label = benchmark.spec.labels[0]
        class_count = label.n_classes
        if class_count is None:
            # As the panel does: the count over the whole dataset.
            class_count = int(np.nanmax(benchmark.targets()[:, 0])) + 1
        if class_count < 2:
            raise ValueError(
                f"{benchmark.dataset_id}: the multiclass label {label.name!r} has "
                f"{class_count} classes"
            )
        return [
            SupervisedUnit(
                name=_file_name(columns[0]),
                kind=kind,
                column_indices=(0,),
                target_columns=(columns[0],),
                output_width=class_count,
                prediction_columns=tuple(
                    class_display_names(class_count, label.class_names)
                ),
            )
        ]
    units = [
        SupervisedUnit(
            name=_file_name(column),
            kind=kind,
            column_indices=(index,),
            target_columns=(column,),
            output_width=1,
            prediction_columns=(column,),
        )
        for index, column in enumerate(columns)
    ]
    names = [unit.name for unit in units]
    if len(set(names)) != len(names):
        raise ValueError(
            f"{benchmark.dataset_id}: the target columns {columns} do not give "
            f"unique file names ({names})"
        )
    return units


@dataclass(frozen=True)
class UnitFolds:
    """The structures one fit uses, as sorted structure-id arrays.

    ``train`` and ``valid`` hold only structures that carry a label of the
    unit; ``predicted`` is every structure of the partition's validation fold,
    then every structure of its test fold, labelled or not.
    """

    split_column: str
    train: np.ndarray
    valid: np.ndarray
    predicted: np.ndarray


def unit_folds(
    benchmark: Benchmark, unit: SupervisedUnit, partition: Partition
) -> UnitFolds:
    """The folds of ``unit`` in ``partition``.

    Raises:
        ValueError: if the train or the validation fold holds no structure with
            a label of the unit.
    """
    targets = benchmark.targets()[:, list(unit.column_indices)]
    labelled = ~np.isnan(targets).all(axis=1)
    train = partition.train[labelled[partition.train]]
    valid = partition.valid[labelled[partition.valid]]
    empty = [
        name for name, rows in (("train", train), ("valid", valid)) if not len(rows)
    ]
    if empty:
        raise ValueError(
            f"{benchmark.dataset_id}: no structure with a label of {unit.name!r} in "
            f"the {', '.join(empty)} fold of {partition.split_column}"
        )
    return UnitFolds(
        split_column=partition.split_column,
        train=train,
        valid=valid,
        predicted=np.concatenate([partition.valid, partition.test]),
    )


class UnitObjective(nn.Module):
    """The loss and the prediction of one unit.

    Holds the unit's targets of every structure of the dataset, so a batch
    needs to carry only its structure ids. A regression target is standardised
    with the mean and standard deviation of the train fold.

    Raises:
        ValueError: if the train fold's regression targets are constant.
    """

    targets: torch.Tensor
    target_mean: torch.Tensor
    target_standard_deviation: torch.Tensor

    def __init__(self, benchmark: Benchmark, unit: SupervisedUnit, train: np.ndarray):
        super().__init__()
        self.kind: TaskKind = unit.kind
        targets = benchmark.targets()[:, list(unit.column_indices)]
        mean, standard_deviation = 0.0, 1.0
        if unit.kind == "regression":
            train_targets = targets[train, 0]
            mean = float(np.mean(train_targets))
            standard_deviation = float(np.std(train_targets))
            if not np.isfinite(standard_deviation) or standard_deviation <= 0.0:
                raise ValueError(
                    f"{benchmark.dataset_id}: the train fold's {unit.name!r} targets "
                    "are constant (or not finite); nothing to regress"
                )
        self.register_buffer("targets", torch.from_numpy(targets).to(torch.float32))
        self.register_buffer(TARGET_MEAN, torch.tensor(mean, dtype=torch.float32))
        self.register_buffer(
            TARGET_STANDARD_DEVIATION,
            torch.tensor(standard_deviation, dtype=torch.float32),
        )

    def loss_terms(
        self, outputs: torch.Tensor, structure_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The summed loss of a batch and the number of labels it is summed
        over; their ratio is the batch's mean loss.

        ``outputs`` is the head's ``(molecules, output_width)``; a missing
        label contributes nothing.
        """
        targets = self.targets[structure_ids]
        present = ~torch.isnan(targets)
        filled = torch.where(present, targets, torch.zeros_like(targets))
        outputs = outputs.float()
        if self.kind == "multiclass":
            losses = F.cross_entropy(
                outputs, filled[:, 0].long(), reduction="none"
            ).unsqueeze(1)
        elif self.kind == "regression":
            standardised = (filled - self.target_mean) / self.target_standard_deviation
            losses = (outputs - standardised) ** 2
        else:
            losses = F.binary_cross_entropy_with_logits(
                outputs, filled, reduction="none"
            )
        losses = torch.where(present, losses, torch.zeros_like(losses))
        return losses.sum(), present.sum()

    def predictions(self, outputs: torch.Tensor) -> torch.Tensor:
        """The head's outputs as the predictions the unit writes."""
        outputs = outputs.float()
        if self.kind == "multiclass":
            return torch.softmax(outputs, dim=-1)
        if self.kind == "regression":
            return outputs * self.target_standard_deviation + self.target_mean
        return torch.sigmoid(outputs)
