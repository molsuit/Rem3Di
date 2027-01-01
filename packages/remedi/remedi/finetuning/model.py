"""The model of one fit: a Rem3Di encoder model and one prediction head.

:func:`load_starting_model` reads the starting model once per run;
:func:`fit_model` gives every fit its own copy of the trained parts (the frozen
MACE featurizer is shared) with the adaptation applied.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import nn

from remedi.configuration.architecture_config import (
    EncoderOnlyArchitectureConfig,
    build_activation,
)
from remedi.finetuning.adapters import (
    AdapterCensus,
    adapter_parameters,
    apply_lora,
)
from remedi.finetuning.config import (
    AdaptationConfig,
    DeepSetConfig,
    FullAdaptationConfig,
    HeadConfig,
    HeadOnlyAdaptationConfig,
    LoraAdaptationConfig,
    ModelConfig,
    MolecularRepresentationMLPConfig,
    RemediModelConfig,
)
from remedi.finetuning.controls import DeepSet, MolecularRepresentationMLP
from remedi.finetuning.covariates import Covariates
from remedi.model.molecular_descriptor import MolecularDescriptor
from remedi.model.portable import ExportedModel, read_exported_model
from remedi.model.preprocessing.preprocessing import PreprocessorWithAtomicEmbedding
from remedi.model.regression_models import FullyConnectedBlock
from remedi.model.remedi_model import REM3DIModel
from remedi.training.data.sample import Sample
from remedi.training.optimization import ParameterGroups, parameter_groups
from remedi_data.config_models import payload_identity

#: Graphs torch keeps per compiled function, as in pretraining.
DYNAMO_CACHE_SIZE_LIMIT = 16


@dataclass(frozen=True)
class StartingModel:
    """The model every fit of a run starts from; never trained itself."""

    architecture: EncoderOnlyArchitectureConfig
    model: REM3DIModel
    #: The ``descriptor_identity`` of the run's predictions.
    descriptor_identity: str
    control: DeepSetConfig | MolecularRepresentationMLPConfig | None = None


@dataclass(frozen=True)
class StartingCheckpoint:
    """Verify the export before resuming, but only build MACE if fits remain."""

    exported: ExportedModel
    config: ModelConfig
    seed: int

    @classmethod
    def read(cls, config: ModelConfig, seed: int) -> StartingCheckpoint:
        return cls(read_exported_model(config.model_directory), config, seed)

    @property
    def descriptor_identity(self) -> str:
        identity = self.exported.spec.identity
        if not isinstance(self.config, RemediModelConfig):
            return payload_identity(
                {
                    "checkpoint": identity,
                    "control": self.config.model_dump(
                        mode="json", exclude={"model_directory", "name"}
                    ),
                }
            )
        if self.config.encoder_weights == "reinitialised":
            return payload_identity(
                {
                    "checkpoint": identity,
                    "encoder_weights": "reinitialised",
                    "seed": self.seed,
                }
            )
        return identity

    def build(self, device: str | torch.device) -> StartingModel:
        control = None if isinstance(self.config, RemediModelConfig) else self.config
        reinitialised = (
            not isinstance(self.config, RemediModelConfig)
            or self.config.encoder_weights == "reinitialised"
        )
        if reinitialised:
            torch.manual_seed(self.seed)
        architecture, model = self.exported.load_encoder(
            torch.device(device), reinitialise_encoder=reinitialised
        )
        return StartingModel(
            architecture=architecture,
            model=model.requires_grad_(False),
            descriptor_identity=self.descriptor_identity,
            control=control,
        )


def load_starting_model(
    config: ModelConfig, device: str | torch.device, seed: int
) -> StartingModel:
    """Load a verified exported model for reuse across fits."""
    return StartingCheckpoint.read(config, seed).build(device)


def compile_featurizer(starting: StartingModel) -> None:
    """Run the starting model's frozen MACE featurizer, which every fit shares,
    through ``torch.compile`` from now on.

    Raises:
        ValueError: without cuequivariance's kernels (no CUDA device, or
            ``MaceConfig.enable_cueq`` off).
    """
    torch._dynamo.config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT
    starting.model.preprocessor.mace_featurizer.compile_features()


class PredictionHead(nn.Module):
    """The prediction head: the body of ``RegressionHead`` with the output
    width of the fit's unit. The descriptor is normalised, the covariates (if
    any) are appended to it, and the hidden blocks and the output layer follow."""

    def __init__(
        self,
        config: HeadConfig,
        descriptor_dimension: int,
        output_width: int,
        covariate_width: int = 0,
    ):
        super().__init__()
        self.initial_norm = nn.LayerNorm(descriptor_dimension)
        widths = [descriptor_dimension + covariate_width, *config.hidden_dimensions]
        self.hidden_block_count = len(config.hidden_dimensions)
        for index, (input_width, hidden_width) in enumerate(pairwise(widths)):
            self.add_module(
                f"fully_connected_{index}",
                FullyConnectedBlock(
                    input_width,
                    hidden_width,
                    build_activation(config.activation),
                    dropout=config.dropout,
                ),
            )
        self.output_linear = nn.Linear(widths[-1], output_width)

    def forward(
        self, descriptor: torch.Tensor, covariates: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden = self.initial_norm(descriptor)
        if covariates is not None:
            hidden = torch.cat([hidden, covariates.to(hidden.dtype)], dim=-1)
        for index in range(self.hidden_block_count):
            hidden = self.get_submodule(f"fully_connected_{index}")(hidden)
        return self.output_linear(hidden)


class SupervisedModel(nn.Module):
    """An encoder model and one head on its flat molecular descriptor, and on
    the covariates of the batch's structures if the fit has any."""

    #: The encoder, or its ``torch.compile`` wrapper.
    _encode: Callable[..., MolecularDescriptor]

    def __init__(
        self,
        encoder_model: REM3DIModel,
        head: PredictionHead,
        covariates: Covariates | None = None,
    ):
        super().__init__()
        self.encoder_model = encoder_model
        self.head = head
        self.covariates = covariates
        self._set_encode(encoder_model.encoder)

    def _set_encode(self, encode: Callable[..., MolecularDescriptor]) -> None:
        # Outside the module registry: a compiled wrapper is a module that holds
        # the encoder again, and the parameters stay registered once.
        object.__setattr__(self, "_encode", encode)

    def compile_encoder(self) -> None:
        """Run the encoder through ``torch.compile`` from now on (dynamic
        shapes). The wrapper shares the encoder's parameters; the graphs are
        built on the first training and the first evaluation batch."""
        self._set_encode(torch.compile(self.encoder_model.encoder, dynamic=True))

    def descriptor(self, sample: Sample) -> torch.Tensor:
        return self._encode(self.encoder_model.preprocessor(sample)).flat

    def forward(self, sample: Sample, structure_ids: torch.Tensor) -> torch.Tensor:
        """The head's outputs for a batch; ``structure_ids`` are the batch's
        structures, in its order (they select the covariates)."""
        covariates = None if self.covariates is None else self.covariates(structure_ids)
        return self.head(self.descriptor(sample), covariates)


class SupervisedControl(nn.Module):
    """Only the raw frozen invariants reach the two trainable layers."""

    def __init__(
        self,
        preprocessor: PreprocessorWithAtomicEmbedding,
        config: DeepSetConfig | MolecularRepresentationMLPConfig,
        head: HeadConfig,
        output_width: int,
    ):
        super().__init__()
        self.preprocessor = preprocessor
        encoder = (
            DeepSet if isinstance(config, DeepSetConfig) else MolecularRepresentationMLP
        )
        self.encoder_model = encoder(config.input_width, config.hidden_width)
        width = head.hidden_dimensions[0]
        self.head = nn.Sequential(
            nn.Dropout(head.dropout),
            nn.Linear(config.hidden_width, width),
            nn.SiLU(),
            nn.Dropout(head.dropout),
            nn.Linear(width, output_width),
        )

    def forward(self, sample: Sample, structure_ids: torch.Tensor) -> torch.Tensor:
        if sample.system_index is None or sample.padding_mask is None:
            raise ValueError(
                "Supervised aggregation needs atom assignments and padding mask"
            )
        with torch.no_grad():
            atoms = self.preprocessor.raw_invariants(sample).float()
        counts = (~sample.padding_mask).sum(dim=1)
        return self.head(self.encoder_model(atoms, sample.system_index, counts))


@dataclass
class FitModel:
    """One fit's model and what of it is trained."""

    model: SupervisedModel | SupervisedControl
    #: The encoder-side parameters the optimiser holds (adapters, or the
    #: encoder and both preprocessors); empty for ``head_only``.
    encoder_groups: ParameterGroups
    head_groups: ParameterGroups
    #: Epochs in which the encoder side is frozen before it joins.
    head_only_epochs: int
    census: AdapterCensus | None

    @property
    def trains_encoder(self) -> bool:
        return bool(self.encoder_groups.all)

    def trained_parameters(self) -> dict[str, nn.Parameter]:
        """Every parameter the optimiser holds, by its name in the model."""
        trained = {
            id(parameter)
            for parameter in (*self.encoder_groups.all, *self.head_groups.all)
        }
        return {
            name: parameter
            for name, parameter in self.model.named_parameters()
            if id(parameter) in trained
        }

    def set_encoder_training(self, training: bool) -> None:
        """Whether the encoder side trains now: its parameters take gradients
        and its dropout is active. The head always trains."""
        for parameter in self.encoder_groups.all:
            parameter.requires_grad_(training)
        self.model.head.train()
        self.model.encoder_model.train(training and self.trains_encoder)


def fit_model(
    starting: StartingModel,
    adaptation: AdaptationConfig,
    head_config: HeadConfig,
    output_width: int,
    *,
    covariates: Covariates | None = None,
    compile_encoder: bool = False,
) -> FitModel:
    """A fresh model for one fit: copies of the starting model's encoder and
    preprocessors around its shared, frozen MACE featurizer, the adaptation
    applied, and a newly initialised head (seed torch first) that also reads
    ``covariates`` if given. With ``compile_encoder`` the adapted encoder runs
    through ``torch.compile``.

    Raises:
        ValueError, TypeError: from :func:`apply_lora`, if the adapters do not
            fit the architecture.
    """
    base = starting.model
    preprocessor = base.preprocessor
    if starting.control is not None:
        control = SupervisedControl(
            preprocessor, starting.control, head_config, output_width
        ).to(next(base.encoder.parameters()).device)
        return FitModel(
            model=control,
            encoder_groups=parameter_groups([control.encoder_model]),
            head_groups=parameter_groups([control.head]),
            head_only_epochs=0,
            census=None,
        )
    encoder_model = REM3DIModel(
        preprocessor=PreprocessorWithAtomicEmbedding(
            mace_featurizer=preprocessor.mace_featurizer,
            atomic_preprocessor=copy.deepcopy(preprocessor.atomic_preprocessor),
            geometric_preprocessor=copy.deepcopy(preprocessor.geometric_preprocessor),
            pad_multiple=preprocessor.pad_multiple,
        ),
        encoder=copy.deepcopy(base.encoder),
    )
    encoder_model.requires_grad_(False)
    device = next(base.encoder.parameters()).device
    head = PredictionHead(
        head_config,
        starting.architecture.dimensions.descriptor_flat_dimension,
        output_width,
        covariate_width=0 if covariates is None else covariates.width,
    ).to(device)
    if covariates is not None:
        covariates = covariates.to(device)

    census: AdapterCensus | None = None
    head_only_epochs = 0
    encoder_groups = ParameterGroups(decayed=[], undecayed=[])
    if isinstance(adaptation, LoraAdaptationConfig):
        census = apply_lora(
            encoder_model,
            starting.architecture,
            adaptation.targets,
            rank=adaptation.rank,
            alpha=adaptation.alpha,
            dropout=adaptation.dropout,
        )
        adapters = adapter_parameters(encoder_model.encoder)
        adapter_identities = {id(parameter) for parameter in adapters}
        encoder_groups = ParameterGroups(
            decayed=adapters,
            undecayed=[
                parameter
                for parameter in encoder_model.encoder.parameters()
                if parameter.requires_grad and id(parameter) not in adapter_identities
            ],
        )
        head_only_epochs = adaptation.head_only_epochs
    elif isinstance(adaptation, FullAdaptationConfig):
        trained = (
            encoder_model.encoder,
            encoder_model.preprocessor.atomic_preprocessor,
            encoder_model.preprocessor.geometric_preprocessor,
        )
        for module in trained:
            module.requires_grad_(True)
        encoder_groups = parameter_groups(trained)
    elif not isinstance(adaptation, HeadOnlyAdaptationConfig):
        raise TypeError(f"unknown adaptation {type(adaptation).__name__}")
    model = SupervisedModel(encoder_model, head, covariates)
    if compile_encoder:
        model.compile_encoder()
    return FitModel(
        model=model,
        encoder_groups=encoder_groups,
        head_groups=parameter_groups([head]),
        head_only_epochs=head_only_epochs,
        census=census,
    )
