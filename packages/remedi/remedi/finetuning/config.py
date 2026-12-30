"""The yaml config of a fine-tuning run (``scripts/finetuning/run_finetune.py``).

One config names the starting model, how it is adapted, the head, the datasets
and the optimisation. The three arms of the ladder differ in the ``adaptation``
block only, and a random-initialisation twin in ``model.encoder_weights``. The
task type and the head's output width come from the benchmark, never from the
yaml, so a head cannot disagree with its dataset.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from remedi.configuration.architecture_config import ActivationName
from remedi.configuration.dataloader_config import DataLoaderConfig
from remedi.configuration.training_config import (
    LearningRateScheduleConfig,
    WarmUpCosineScheduleConfig,
)
from remedi.finetuning.adapters import LoraTarget
from remedi_data.config_models import StrictModel

#: Names end up in predictions file names, whose fields are joined by ``__``.
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _checked_name(name: str) -> str:
    if not _NAME_PATTERN.match(name) or "__" in name:
        raise ValueError(
            f"{name!r} is not a usable name: letters, digits, '.', '-' and single "
            "underscores only (it becomes part of the predictions file names)"
        )
    return name


class TrainingRunModelConfig(StrictModel):
    """Start from a training run's checkpoint directory
    (:mod:`remedi.model.checkpoint`)."""

    kind: Literal["training_run"] = "training_run"
    #: The ``descriptor_name`` of the predictions; what pairs a fine-tuned arm
    #: with the frozen panel arm of the same model.
    name: str
    directory: Path
    #: ``reinitialised`` keeps the run's architecture, preprocessors and
    #: normalisation statistics and draws a new random encoder (from the
    #: config's ``seed``): the random-initialisation twin of an arm.
    encoder_weights: Literal["pretrained", "reinitialised"] = "pretrained"
    #: Replaces the exported MACE featurizer the run's architecture names (an
    #: absolute path of the machine it was trained on).
    featurizer_directory: Path | None = None

    _name_is_usable = field_validator("name")(_checked_name)


class _SupervisedControlConfig(StrictModel):
    name: str
    directory: Path
    input_width: int = Field(gt=0)
    hidden_width: int = Field(gt=0)

    _name_is_usable = field_validator("name")(_checked_name)


class DeepSetConfig(_SupervisedControlConfig):
    kind: Literal["deep_set"] = "deep_set"


class MolecularRepresentationMLPConfig(_SupervisedControlConfig):
    kind: Literal["molecular_representation_mlp"] = "molecular_representation_mlp"


ModelConfig = Annotated[
    TrainingRunModelConfig | DeepSetConfig | MolecularRepresentationMLPConfig,
    Field(discriminator="kind"),
]


class HeadOnlyAdaptationConfig(StrictModel):
    """Train the head on the untouched encoder (in ``eval`` mode): the control
    that isolates the adaptation with everything else identical."""

    kind: Literal["head_only"] = "head_only"


class LoraAdaptationConfig(StrictModel):
    """Train low-rank adapters on the named groups of linear layers, and the head."""

    kind: Literal["lora"] = "lora"
    rank: int = Field(gt=0)
    alpha: float = Field(gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    targets: list[LoraTarget] = Field(
        default_factory=lambda: [
            LoraTarget.attention,
            LoraTarget.feed_forward,
            LoraTarget.aggregator,
        ],
        min_length=1,
    )
    #: Epochs in which only the head trains before the adapters join.
    head_only_epochs: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _targets_are_unique(self) -> Self:
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"the LoRA targets {self.targets} repeat")
        return self


class FullAdaptationConfig(StrictModel):
    """Train the encoder, the parameters of both preprocessors, and the head."""

    kind: Literal["full"] = "full"


AdaptationConfig = Annotated[
    HeadOnlyAdaptationConfig | LoraAdaptationConfig | FullAdaptationConfig,
    Field(discriminator="kind"),
]


class HeadConfig(StrictModel):
    """The prediction head on the flat molecular descriptor: a LayerNorm on the
    descriptor, the hidden blocks (linear, LayerNorm, activation, dropout) and
    a final linear layer of the unit's output width. Covariates
    (``data.covariates``) are appended to the normalised descriptor."""

    hidden_dimensions: list[int] = Field(default_factory=lambda: [256])
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    activation: ActivationName = "silu"

    @field_validator("hidden_dimensions")
    @classmethod
    def _widths_are_positive(cls, widths: list[int]) -> list[int]:
        if any(width <= 0 for width in widths):
            raise ValueError(f"hidden_dimensions {widths} must be positive")
        return widths


class CovariatesConfig(StrictModel):
    """Columns of the benchmark's table the head reads next to the descriptor:
    what the label depends on besides the molecule (reaction conditions)."""

    #: Standardised with the train fold of every fit.
    numeric: list[str] = Field(default_factory=list)
    #: Categorical columns, one indicator per value.
    one_hot: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _names_some_column(self) -> Self:
        columns = [*self.numeric, *self.one_hot]
        if not columns:
            raise ValueError("covariates need a numeric or a one_hot column")
        if len(set(columns)) != len(columns):
            raise ValueError(f"covariate columns repeat: {columns}")
        return self


class FinetuneDataConfig(StrictModel):
    #: Where the benchmark datasets live (one directory per ``dataset_id``).
    eval_root: Path
    #: One array task per entry.
    dataset_ids: list[str] = Field(min_length=1)
    #: The i-th split column runs with seed ``seed + i``, as in the panel.
    split_columns: list[str] = Field(min_length=1)
    #: Table columns of every dataset that the head gets as inputs; ``None``
    #: gives the head the molecular descriptor alone.
    covariates: CovariatesConfig | None = None
    dataloader: DataLoaderConfig

    @model_validator(mode="after")
    def _entries_are_unique(self) -> Self:
        for name, values in (
            ("dataset_ids", self.dataset_ids),
            ("split_columns", self.split_columns),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"{name} repeat: {values}")
        return self


class OptimisationConfig(StrictModel):
    epochs: int = Field(gt=0)
    #: Peak learning rate of the adapters, or of the encoder for ``kind: full``.
    learning_rate: float = Field(gt=0)
    #: Peak learning rate of the head.
    head_learning_rate: float = Field(gt=0)
    learning_rate_schedule: LearningRateScheduleConfig = WarmUpCosineScheduleConfig()
    #: AdamW weight decay on the weight matrices of linear layers and on the
    #: adapter matrices (which decays an adapter towards the pretrained layer).
    weight_decay: float = Field(ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    #: Epochs without a better validation loss after which a fit stops.
    early_stopping_patience: int = Field(gt=0)


class FinetuneConfig(StrictModel):
    #: The ``learner_name`` of the predictions.
    name: str
    model: ModelConfig
    adaptation: AdaptationConfig
    head: HeadConfig = HeadConfig()
    data: FinetuneDataConfig
    optimisation: OptimisationConfig
    seed: int = 0
    #: A run writes ``<output_root>/<dataset_id>/``.
    output_root: Path
    #: Keep each fit's trained state (adapters, head, target statistics) under
    #: ``adapters/``. For ``kind: full`` that is the whole encoder per fit.
    save_trained_state: bool = True
    #: Run the MACE featurizer and every fit's encoder through ``torch.compile``
    #: (needs a CUDA device with cuequivariance's kernels, and gcc 15).
    compile: bool = False

    _name_is_usable = field_validator("name")(_checked_name)

    @model_validator(mode="after")
    def _adapters_train_at_all(self) -> Self:
        adaptation = self.adaptation
        if not isinstance(self.model, TrainingRunModelConfig):
            if (
                not isinstance(adaptation, FullAdaptationConfig)
                or self.compile
                or self.data.covariates is not None
            ):
                raise ValueError(
                    "Supervised controls require full training without compilation or covariates"
                )
            if self.head.activation != "silu" or len(self.head.hidden_dimensions) != 1:
                raise ValueError("Supervised controls require one SiLU head layer")
        if (
            isinstance(adaptation, LoraAdaptationConfig)
            and adaptation.head_only_epochs >= self.optimisation.epochs
        ):
            raise ValueError(
                f"head_only_epochs ({adaptation.head_only_epochs}) must be below "
                f"epochs ({self.optimisation.epochs}): otherwise the adapters of a "
                "run labelled lora never train"
            )
        return self

    @property
    def learner_kind(self) -> str:
        return f"finetune_{self.adaptation.kind}"

    def learner_identity(self) -> str:
        """sha256 over everything that changes a fit except the starting model
        (the predictions' descriptor identity): no paths, no dataset list, and
        nothing about how batches are loaded beyond how they are formed. A
        config without covariates keeps the identity it had before they
        existed."""
        data_exclusions: dict[str, bool | set[str]] = {
            "eval_root": True,
            "dataset_ids": True,
            "split_columns": True,
            "dataloader": {
                "num_workers",
                "prefetch_factor",
                "persistent_workers",
                "pin_memory",
            },
        }
        if self.data.covariates is None:
            data_exclusions["covariates"] = True
        content = self.model_dump_json(
            exclude={
                "model": True,
                "output_root": True,
                "save_trained_state": True,
                "compile": True,
                "data": data_exclusions,
            }
        )
        return hashlib.sha256(content.encode()).hexdigest()
