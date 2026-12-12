"""The model of one fit: a Rem3Di encoder model and one prediction head.

:func:`load_starting_model` reads the starting model once per run;
:func:`fit_model` gives every fit its own copy of the trained parts (the frozen
MACE featurizer is shared) with the adaptation applied.
"""

from __future__ import annotations

import copy
import hashlib
import json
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
    FullAdaptationConfig,
    HeadConfig,
    HeadOnlyAdaptationConfig,
    LoraAdaptationConfig,
    TrainingRunModelConfig,
)
from remedi.model.checkpoint import (
    ATOMIC_PREPROCESSOR_FILENAME,
    GEOMETRIC_PREPROCESSOR_FILENAME,
    checkpoint_identity,
    load_encoder_model,
)
from remedi.model.molecular_descriptor import MolecularDescriptor
from remedi.model.preprocessing.preprocessing import PreprocessorWithAtomicEmbedding
from remedi.model.regression_models import FullyConnectedBlock
from remedi.model.remedi_model import REM3DIModel
from remedi.training.data.sample import Sample
from remedi.training.optimization import ParameterGroups, parameter_groups

#: Graphs torch keeps per compiled function, as in pretraining.
DYNAMO_CACHE_SIZE_LIMIT = 16


@dataclass(frozen=True)
class StartingModel:
    """The model every fit of a run starts from; never trained itself."""

    architecture: EncoderOnlyArchitectureConfig
    model: REM3DIModel
    #: The ``descriptor_identity`` of the run's predictions.
    descriptor_identity: str


def load_starting_model(
    config: TrainingRunModelConfig, device: str | torch.device, seed: int
) -> StartingModel:
    """The starting model of ``config`` on ``device``, in ``eval`` mode.

    ``encoder_weights: reinitialised`` seeds torch with ``seed``, builds the
    architecture and loads only the run's preprocessors.

    Raises:
        FileNotFoundError: if the run lacks its architecture or a weight file.
        ValueError: if the architecture names no MACE featurizer.
        RuntimeError: if a weight file does not fit the architecture.
    """
    reinitialised = config.encoder_weights == "reinitialised"
    if reinitialised:
        torch.manual_seed(seed)
    architecture, model = load_encoder_model(
        config.directory,
        device,
        featurizer_directory=config.featurizer_directory,
        files=(
            (ATOMIC_PREPROCESSOR_FILENAME, GEOMETRIC_PREPROCESSOR_FILENAME)
            if reinitialised
            else None
        ),
    )
    identity = checkpoint_identity(config.directory, architecture)
    if reinitialised:
        identity = hashlib.sha256(
            json.dumps(
                {
                    "checkpoint": identity,
                    "encoder_weights": "reinitialised",
                    "seed": seed,
                }
            ).encode()
        ).hexdigest()
    model.requires_grad_(False)
    return StartingModel(
        architecture=architecture, model=model, descriptor_identity=identity
    )


def compile_featurizer(starting: StartingModel) -> None:
    """Run the starting model's frozen MACE featurizer, which every fit shares,
    through ``torch.compile`` from now on.

    Raises:
        ValueError: without cuequivariance's kernels (no CUDA device, or
            ``MaceConfig.enable_cueq`` off).
    """
    torch._dynamo.config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT
    starting.model.preprocessor.mace_featurizer.compile_features()


def build_head(
    config: HeadConfig, input_dimension: int, output_width: int
) -> nn.Module:
    """The prediction head: the body of ``RegressionHead`` with the output
    width of the fit's unit."""
    head = nn.Sequential()
    head.add_module("initial_norm", nn.LayerNorm(input_dimension))
    widths = [input_dimension, *config.hidden_dimensions]
    for index, (input_width, hidden_width) in enumerate(pairwise(widths)):
        head.add_module(
            f"fully_connected_{index}",
            FullyConnectedBlock(
                input_width,
                hidden_width,
                build_activation(config.activation),
                dropout=config.dropout,
            ),
        )
    head.add_module("output_linear", nn.Linear(widths[-1], output_width))
    return head


class SupervisedModel(nn.Module):
    """An encoder model and one head on its flat molecular descriptor."""

    #: The encoder, or its ``torch.compile`` wrapper.
    _encode: Callable[..., MolecularDescriptor]

    def __init__(self, encoder_model: REM3DIModel, head: nn.Module):
        super().__init__()
        self.encoder_model = encoder_model
        self.head = head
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

    def forward(self, sample: Sample) -> torch.Tensor:
        return self.head(self.descriptor(sample))


@dataclass
class FitModel:
    """One fit's model and what of it is trained."""

    model: SupervisedModel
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
    compile_encoder: bool = False,
) -> FitModel:
    """A fresh model for one fit: copies of the starting model's encoder and
    preprocessors around its shared, frozen MACE featurizer, the adaptation
    applied, and a newly initialised head (seed torch first). With
    ``compile_encoder`` the adapted encoder runs through ``torch.compile``.

    Raises:
        ValueError, TypeError: from :func:`apply_lora`, if the adapters do not
            fit the architecture.
    """
    base = starting.model
    preprocessor = base.preprocessor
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
    head = build_head(
        head_config,
        starting.architecture.dimensions.descriptor_flat_dimension,
        output_width,
    ).to(device)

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
    model = SupervisedModel(encoder_model, head)
    if compile_encoder:
        model.compile_encoder()
    return FitModel(
        model=model,
        encoder_groups=encoder_groups,
        head_groups=parameter_groups([head]),
        head_only_epochs=head_only_epochs,
        census=census,
    )
