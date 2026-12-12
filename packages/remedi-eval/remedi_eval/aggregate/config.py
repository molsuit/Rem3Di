"""The yaml config of an arm comparison (``scripts/evaluation/compare_arms.py``).

An *arm* is one (descriptor, conformer strategy, learner) triple; the comparison bootstraps every
arm's test-fold score from its stored predictions and compares every pair of
arms on every dataset they share.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResamplingUnit(StrEnum):
    """What one bootstrap draw takes from the test fold.

    ``scaffold`` draws whole Bemis-Murcko scaffold groups (molecules of one
    scaffold are correlated, so drawing them one by one makes intervals too
    narrow on scaffold-split test folds); an acyclic molecule is its own group.
    ``molecule`` draws single rows, stratified by class for a binary benchmark.
    """

    molecule = "molecule"
    scaffold = "scaffold"


class BootstrapConfig(BaseModel):
    """How replicates of a test fold are drawn and summarised."""

    model_config = ConfigDict(extra="forbid")

    n_resamples: int = Field(2000, ge=100)
    random_seed: int = 0
    #: Each replicate also draws the split columns (the fits) with
    #: replacement, the same draw for every arm, so intervals cover re-fit
    #: noise as well as which molecules form the test fold.
    resample_splits: bool = True
    confidence: float = Field(0.95, gt=0.0, lt=1.0)
    #: A dataset whose share of dropped replicates (a scored column lost a
    #: class or every label) exceeds this is flagged in the outputs.
    max_dropped_fraction: float = Field(0.05, ge=0.0, lt=1.0)
    default_resampling_unit: ResamplingUnit = ResamplingUnit.scaffold
    #: Per-dataset overrides of ``default_resampling_unit``.
    resampling_units: dict[str, ResamplingUnit] = Field(default_factory=dict)

    def resampling_unit(self, dataset_id: str) -> ResamplingUnit:
        return self.resampling_units.get(dataset_id, self.default_resampling_unit)


class ArmConfig(BaseModel):
    """One arm to compare. ``run_root`` is needed only when the arm's
    predictions for one dataset exist in more than one of the comparison's runs."""

    model_config = ConfigDict(extra="forbid")

    descriptor_name: str
    learner_name: str
    #: The conformer strategy's name; ``single`` is what a panel without
    #: strategies runs (and what runs made before strategies existed are).
    conformer_strategy: str = "single"
    run_root: Path | None = None
    #: Display name; ``<descriptor_name> + <learner_name>`` by default, with
    #: the conformer strategy in between unless it is ``single``.
    label: str | None = None

    @property
    def display_label(self) -> str:
        if self.label:
            return self.label
        parts = [self.descriptor_name, self.learner_name]
        if self.conformer_strategy != "single":
            parts.insert(1, self.conformer_strategy)
        return " + ".join(parts)


class ComparisonConfig(BaseModel):
    """Which runs, arms and datasets to compare, and where to write the result."""

    model_config = ConfigDict(extra="forbid")

    #: Output roots, each holding ``predictions/index.csv``. An entry may be a
    #: glob pattern (``finetune_runs/lora_rank_8/*``: one run root per dataset).
    run_roots: list[Path] = Field(min_length=1)
    #: Where the benchmark datasets live (one directory per ``dataset_id``).
    eval_root: Path
    #: False also compares arms whose predictions were made on other
    #: structures of the same rows than ``eval_root`` holds (the datasets with
    #: another geometry); labels, folds and target columns must still agree.
    same_structures: bool = True
    output_root: Path
    #: The arms to compare, in display order; every arm found by default.
    arms: list[ArmConfig] | None = None
    #: Restrict to these datasets; every dataset with predictions by default.
    dataset_ids: list[str] | None = None
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    #: Benjamini-Hochberg level over the datasets of one arm pair.
    false_discovery_rate: float = Field(0.05, gt=0.0, lt=1.0)
    #: Datasets bootstrapped in parallel.
    workers: int = Field(1, ge=1)
    #: False re-raises the first dataset that fails instead of recording it.
    keep_going: bool = True

    @model_validator(mode="after")
    def _arm_labels_are_unique(self) -> ComparisonConfig:
        if self.arms is not None:
            labels = [arm.display_label for arm in self.arms]
            repeated = sorted({label for label in labels if labels.count(label) > 1})
            if repeated:
                raise ValueError(f"arm labels {repeated} repeat; give each a label")
        return self
