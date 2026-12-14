"""Write a dataset again with seeded random split columns beside its own.

The MoleculeNet paper recommends a random split for the regression sets, and
the published baselines on ESOL, FreeSolv and Lipophilicity are reported under
one, so a scaffold-split score cannot be compared with them. The preparer
writes those columns for a dataset whose catalog entry asks for them
(``random_splits``), but rebuilding a dataset that already exists is not an
option: conformer embedding runs with RDKit's default random seed, so a rebuild
gives different geometries and the scores stop being comparable with every
earlier run.

This module therefore derives a new dataset from an existing one: the same
rows with the *same structures*, the random split columns added and the spec
extended. It goes through :func:`remedi_data.build.write_dataset`, so every
format invariant is checked again.

A dataset that fails is logged and the rest still finish; a dataset already at
the output root is skipped unless ``overwrite`` is set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from remedi_data.build.write import write_dataset
from remedi_data.chemistry.splits import random_split_columns, random_split_notice
from remedi_data.dataset.dataset import Dataset
from remedi_data.format import read_bundle

logger = logging.getLogger(__name__)


class RandomSplitDatasetsConfig(BaseModel):
    """Which datasets to rewrite, and how to cut the random partition."""

    model_config = ConfigDict(extra="forbid")

    #: Where the source datasets live, one directory per ``dataset_id``.
    source_root: Path
    #: Where the rewritten datasets go; must differ from ``source_root``, so a
    #: run never disturbs the datasets other jobs are reading.
    output_root: Path
    dataset_ids: list[str] = Field(min_length=1)
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5], min_length=1)
    train_fraction: float = Field(default=0.8, gt=0.0, lt=1.0)
    valid_fraction: float = Field(default=0.1, gt=0.0, lt=1.0)
    #: Rewrite a dataset that is already at the output root.
    overwrite: bool = False
    #: Processes that check the structure invariants of one dataset.
    workers: int = 1

    @model_validator(mode="after")
    def check_roots_and_fractions(self) -> RandomSplitDatasetsConfig:
        if self.source_root.resolve() == self.output_root.resolve():
            raise ValueError(
                f"output_root must differ from source_root ({self.source_root}); "
                "rewriting a dataset in place would disturb running jobs"
            )
        if self.train_fraction + self.valid_fraction >= 1.0:
            raise ValueError("the train and valid fractions leave no test fold")
        return self


@dataclass(frozen=True)
class RandomSplitReport:
    """What one rewritten dataset holds."""

    dataset_id: str
    directory: Path
    rows: int
    added_columns: list[str]
    #: The source's structures hash; the rewritten dataset must repeat it.
    structures_sha256: str


@dataclass(frozen=True)
class RandomSplitFailure:
    """One dataset that could not be rewritten."""

    dataset_id: str
    error: str


@dataclass
class RandomSplitRunSummary:
    """The reports and failures of one run."""

    reports: list[RandomSplitReport] = field(default_factory=list)
    failures: list[RandomSplitFailure] = field(default_factory=list)


def write_random_split_dataset(
    dataset_id: str, config: RandomSplitDatasetsConfig
) -> RandomSplitReport:
    """Rewrite one dataset with the random split columns added.

    Raises:
        FileNotFoundError: if the source dataset is not at ``source_root``.
        ValueError: if the dataset declares no evaluation block to extend, or
            already has a column the run would write.
        RuntimeError: if the rewritten dataset does not repeat the source's
            structures (the point of deriving instead of rebuilding).
        BundleValidationError: if the rewritten dataset fails an invariant.
    """
    source_directory = config.source_root / dataset_id
    if not source_directory.is_dir():
        raise FileNotFoundError(f"no dataset at {source_directory}")
    bundle = read_bundle(source_directory)
    if bundle.spec.evaluation is None:
        raise ValueError(f"{dataset_id} declares no evaluation block to extend")
    source = Dataset.open(source_directory)
    source_structures_sha256 = source.structures_sha256()

    table = bundle.table.copy()
    columns = random_split_columns(
        len(table),
        list(config.seeds),
        train_fraction=config.train_fraction,
        valid_fraction=config.valid_fraction,
    )
    clashes = sorted(set(columns) & set(table.columns))
    if clashes:
        raise ValueError(f"{dataset_id} already has the split columns {clashes}")
    for name, values in columns.items():
        table[name] = values

    spec = bundle.spec.model_copy(deep=True)
    assert spec.evaluation is not None  # checked above; narrows the type
    spec.evaluation.split_columns = [*spec.evaluation.split_columns, *columns]
    provenance = bundle.provenance.model_copy(deep=True)
    provenance.notices = [
        *provenance.notices,
        random_split_notice(
            list(config.seeds), config.train_fraction, config.valid_fraction
        ),
    ]

    directory = config.output_root / dataset_id
    written = write_dataset(
        spec,
        table[spec.expected_columns()],
        [source.read_structures()],
        provenance,
        directory,
        workers=config.workers,
    )
    written_structures = (
        None if written.outputs is None else written.outputs.structures_sha256
    )
    if written_structures != source_structures_sha256:
        raise RuntimeError(
            f"{dataset_id}: the rewritten structures hash {written_structures} is "
            f"not the source's {source_structures_sha256}; the derived dataset "
            "must keep the geometries of the dataset it came from"
        )
    logger.info(
        "%s: wrote %d rows with %d random split columns to %s",
        dataset_id,
        len(table),
        len(columns),
        directory,
    )
    return RandomSplitReport(
        dataset_id=dataset_id,
        directory=directory,
        rows=len(table),
        added_columns=list(columns),
        structures_sha256=source_structures_sha256,
    )


def write_random_split_datasets(
    config: RandomSplitDatasetsConfig,
) -> RandomSplitRunSummary:
    """Rewrite every dataset of ``config``; a failing one does not stop the rest."""
    summary = RandomSplitRunSummary()
    for dataset_id in config.dataset_ids:
        directory = config.output_root / dataset_id
        if directory.is_dir() and not config.overwrite:
            logger.info("%s: already at %s, skipped", dataset_id, directory)
            continue
        try:
            summary.reports.append(write_random_split_dataset(dataset_id, config))
        except Exception as error:
            logger.exception("%s: rewriting with random splits failed", dataset_id)
            summary.failures.append(
                RandomSplitFailure(dataset_id=dataset_id, error=repr(error))
            )
    return summary
