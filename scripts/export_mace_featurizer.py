"""Export the local layers of a mace-torch model as a remedi featurizer directory.

Development only: it needs mace-torch (the workspace's mace dependency group). The model file is
loaded with the fork's loader, converted to cuequivariance with mace's own converter
(which maps e3nn's weights, the symmetric contractions included, to cuequivariance's
layout), and its weights are renamed to those of
``remedi.model.featurizer.MaceFeaturizer``. The directory gets ``featurizer.yaml`` and
``weights.pt`` (float64). The export then checks that the featurizer's node features
equal the model's own on a few molecules (float64, CPU; the model's derived
constants, such as the symmetric contractions' basis, recomputed in float64, as a
model trained in float32 stores them rounded) and refuses to finish otherwise.

Supported: MACE and ScaleShiftMACE (MACE-OFF23) and PolarMACE (MACE-POLAR-1) with the
RealAgnostic(Residual)(NonLinear) interactions, the Bessel radial basis and no
distance transform. MACE-OFF23 medium is ``~/.cache/mace/MACE-OFF23_medium.model``
(``mace.calculators.foundations_models.mace_off(model="medium")`` downloads it).

    uv run python scripts/export_mace_featurizer.py <model file> <output directory>
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from ase import Atoms
from ase.build import molecule

from remedi.model.featurizer.export_format import (
    CONFIG_FILENAME,
    WEIGHTS_FILENAME,
    BesselRadialBasis,
    FeaturizerExport,
    LayerConfig,
    RealAgnosticLayer,
    RealAgnosticResidualLayer,
    RealAgnosticResidualNonlinearLayer,
    SourceModel,
)
from remedi.model.featurizer.mace_featurizer import load_featurizer
from remedi.training.data.sample import MoleculeCollator, Sample
from remedi_data.format import sha256_of_file
from remedi_data.yaml_io import write_model

#: A mace-torch model or one of its modules: read by attribute, as mace-torch does
#: not type its modules' attributes.
MaceModule = Any

#: The largest relative difference to the model's own node features (its derived
#: constants computed in float64) the export accepts; the featurizer matches to
#: ~1e-15.
CHECK_TOLERANCE = 1e-10
_INTERACTION_KINDS = {
    "RealAgnosticInteractionBlock": "real_agnostic",
    "RealAgnosticResidualInteractionBlock": "real_agnostic_residual",
    "RealAgnosticResidualNonLinearInteractionBlock": (
        "real_agnostic_residual_nonlinear"
    ),
}


def load_model(model_path: Path) -> MaceModule:
    """The mace-torch model in ``model_path`` (any MACE whole-model file, older
    PolarMACE class paths included) in float64 on the CPU."""
    from mace.modules.polar.conversion import load_model_file

    return load_model_file(str(model_path), map_location="cpu").double().eval()


def _edge_vector_order(model: MaceModule) -> Literal["xyz", "yzx"]:
    from mace.modules.models import MACE
    from mace.modules.polar.model import PolarMACE

    if hasattr(model, "joint_embedding"):
        raise ValueError(
            "the model embeds the total charge and spin into its node features; "
            "the featurizer does not supply them"
        )
    if isinstance(model, PolarMACE):
        return "yzx"
    if isinstance(model, MACE):
        return "xyz"
    raise ValueError(f"the featurizer does not support {type(model).__name__} models")


def _activation_scale(perceptron: MaceModule) -> float:
    """The second-moment normalisation of an e3nn ``FullyConnectedNet``'s SiLU."""
    activation = perceptron.layer0.act
    if activation.f is not torch.nn.functional.silu:
        raise ValueError(f"radial network activation {activation.f} is not SiLU")
    return 1.0 if activation._is_id else float(activation.cst)


def _layer_config(
    index: int, interaction: MaceModule, product: MaceModule
) -> LayerConfig:
    name = type(interaction).__name__
    if name not in _INTERACTION_KINDS:
        raise ValueError(f"interaction {index} ({name}) is not supported")
    common: dict[str, Any] = {
        "node_features_irreps": str(interaction.node_feats_irreps),
        "edge_irreps": str(interaction.edge_irreps),
        "target_irreps": str(interaction.target_irreps),
        "hidden_irreps": str(product.linear.irreps_out),
        "average_neighbor_count": float(interaction.avg_num_neighbors),
        "product_residual": bool(product.use_sc),
    }
    kind = _INTERACTION_KINDS[name]
    if kind == "real_agnostic_residual_nonlinear":
        gate = interaction.equivariant_nonlin
        if gate._act_scalar is not torch.nn.functional.silu or gate._act_gate not in (
            torch.sigmoid,
            torch.nn.functional.sigmoid,
        ):
            raise ValueError(f"interaction {index}: gate activations not SiLU/sigmoid")
        return RealAgnosticResidualNonlinearLayer(
            **common,
            radial_hidden_widths=list(interaction.conv_tp_weights.hs[1:-1]),
            density_hidden_widths=list(interaction.density_fn.hs[1:-1]),
            scalar_activation_scale=float(gate._scalar_cst),
            gate_activation_scale=float(gate._gate_cst),
        )
    layer_class = (
        RealAgnosticLayer if kind == "real_agnostic" else RealAgnosticResidualLayer
    )
    return layer_class(
        **common,
        radial_hidden_widths=list(interaction.conv_tp_weights.hs[1:-1]),
        radial_activation_scale=_activation_scale(interaction.conv_tp_weights),
    )


def featurizer_config(
    model: MaceModule, converted: MaceModule, model_path: Path
) -> FeaturizerExport:
    """The ``featurizer.yaml`` of ``model`` (``converted``: its cuequivariance
    conversion, whose layers the export reads)."""
    from e3nn import o3
    from mace.tools.scripts_utils import extract_config_mace_model

    edge_vector_order = _edge_vector_order(model)
    settings = extract_config_mace_model(model)
    if settings.get("radial_type", "bessel") != "bessel":
        raise ValueError(f"radial basis {settings['radial_type']} is not supported")
    if settings.get("distance_transform") not in (None, "None"):
        raise ValueError("distance transforms are not supported")
    max_degree = int(settings["max_ell"])
    if model.spherical_harmonics.irreps_out != o3.Irreps.spherical_harmonics(
        max_degree
    ):
        raise ValueError("only spherical harmonics of natural parity are supported")
    correlation = settings["correlation"]
    correlations = correlation if isinstance(correlation, list) else [correlation]
    if len(set(correlations)) != 1:
        raise ValueError(f"layers of different correlation {correlations}")
    return FeaturizerExport(
        source=SourceModel(
            file_name=model_path.name,
            sha256=sha256_of_file(model_path),
            model_class=type(model).__name__,
        ),
        r_max=float(model.r_max),
        atomic_numbers=[int(number) for number in model.atomic_numbers],
        edge_vector_order=edge_vector_order,
        spherical_harmonics_max_degree=max_degree,
        radial=BesselRadialBasis(
            number_of_functions=int(settings["num_bessel"]),
            polynomial_cutoff_power=int(settings["num_polynomial_cutoff"]),
            cutoff_in_radial_features=bool(settings.get("apply_cutoff", True)),
        ),
        correlation=int(correlations[0]),
        reduced_clebsch_gordan_basis=bool(settings.get("use_reduced_cg", True)),
        element_agnostic_product=bool(settings.get("use_agnostic_product", False)),
        layers=[
            _layer_config(index, interaction, product)
            for index, (interaction, product) in enumerate(
                zip(converted.interactions, converted.products, strict=True)
            )
        ],
    )


def _linear(module: MaceModule) -> torch.Tensor:
    """An e3nn-layout linear's weights as cuequivariance's ``[1, weights]``."""
    return module.weight.detach().reshape(1, -1)


def _element_table(module: MaceModule, number_of_elements: int) -> torch.Tensor:
    """The weights of a linear from the one-hot elements, ``[elements, channels]``."""
    return module.weight.detach().reshape(number_of_elements, -1)


def _element_linear(skip: MaceModule, number_of_elements: int) -> torch.Tensor:
    """An e3nn ``FullyConnectedTensorProduct`` of features with the one-hot elements
    as the weights of an element-indexed linear, ``[elements, weights]``.

    With one-hot elements only the paths ``l x 0e -> l`` contribute, each with
    weights ``[input channels, elements, output channels]`` normalised by
    1/sqrt(input channels * elements); the linear normalises by
    1/sqrt(input channels).
    """
    blocks = []
    for _, instruction, weight in skip.weight_views(yield_instruction=True):
        if instruction.connection_mode != "uvw":
            raise ValueError(f"skip path {instruction} is not fully connected")
        blocks.append(weight.detach().permute(1, 0, 2).reshape(number_of_elements, -1))
    return torch.cat(blocks, dim=1) / math.sqrt(number_of_elements)


def featurizer_weights(
    model: MaceModule, converted: MaceModule, config: FeaturizerExport
) -> dict[str, torch.Tensor]:
    """The state dict of the featurizer: ``converted``'s weights (``model``'s e3nn
    skip tensor products) under the featurizer's names."""
    number_of_elements = len(config.atomic_numbers)
    weights = {
        "node_embedding.weight": _element_table(
            converted.node_embedding.linear, number_of_elements
        ),
    }
    for index, layer in enumerate(config.layers):
        interaction = converted.interactions[index]
        prefix = f"interactions.{index}."
        weights[prefix + "linear_up.weight"] = _linear(interaction.linear_up)
        if isinstance(layer, RealAgnosticResidualNonlinearLayer):
            for name in ("source_embedding", "target_embedding"):
                weights[prefix + f"{name}.weight"] = _element_table(
                    getattr(interaction, name), number_of_elements
                )
            for name, source in (
                ("skip", "skip_tp"),
                ("linear_residual", "linear_res"),
                ("linear_message", "linear_1"),
                ("linear_output", "linear_2"),
            ):
                weights[prefix + f"{name}.weight"] = _linear(
                    getattr(interaction, source)
                )
            for name, source in (
                ("radial", "conv_tp_weights"),
                ("density", "density_fn"),
            ):
                for key, value in getattr(interaction, source).state_dict().items():
                    weights[prefix + f"{name}.{key}"] = value
            weights[prefix + "alpha"] = interaction.alpha.detach()
            weights[prefix + "beta"] = interaction.beta.detach()
        else:
            weights[prefix + "linear.weight"] = _linear(interaction.linear)
            for layer_index in range(len(layer.radial_hidden_widths) + 1):
                weights[prefix + f"radial.weights.{layer_index}"] = getattr(
                    interaction.conv_tp_weights, f"layer{layer_index}"
                ).weight.detach()
            weights[prefix + "skip.weight"] = _element_linear(
                model.interactions[index].skip_tp, number_of_elements
            )
        contraction = converted.products[index].symmetric_contractions
        prefix = f"products.{index}."
        weights[prefix + "symmetric_contraction.weight"] = contraction.weight.detach()
        if getattr(contraction, "projection", None) is not None:
            weights[prefix + "symmetric_contraction.projection"] = (
                contraction.projection
            )
        weights[prefix + "linear.weight"] = _linear(converted.products[index].linear)
    return {
        name: value.detach().to(torch.float64).contiguous().clone()
        for name, value in weights.items()
    }


def check_molecules() -> list[Atoms]:
    """Molecules of H, C, N and O off their symmetric frames, and two waters beyond
    each other's cutoff."""
    structures = [molecule(name) for name in ("CH3CH2OH", "C6H6", "CH3CONH2")]
    distant_waters = molecule("H2O") + molecule("H2O")
    distant_waters.positions[3:] += [12.0, 0.0, 0.0]
    structures.append(distant_waters)
    generator = np.random.default_rng(0)
    for atoms in structures:
        atoms.positions += 0.05 * generator.standard_normal(atoms.positions.shape)
    return structures


#: The constants of the featurizer's layers that a model computes on construction
#: (rounded to float32 in a model trained in float32): the Bessel radial basis,
#: e3nn's Wigner 3j coefficients and the symmetric contractions' basis.
_DERIVED_CONSTANTS = ("bessel_weights", "prefactor", "_w3j_", "U_matrix_")


def recompute_derived_constants(model: MaceModule) -> float:
    """Replace the stored derived constants of ``model``'s local layers by the ones
    a float64 build of its configuration computes; the largest change.

    A model trained in float32 (MACE-POLAR-1) stores them rounded to float32 (errors
    up to ~1e-7), and its float64 features carry that rounding; the featurizer
    computes them in float64.
    """
    from mace.tools.compile import disable_e3nn_codegen
    from mace.tools.scripts_utils import extract_config_mace_model

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with disable_e3nn_codegen():
            exact = model.__class__(**extract_config_mace_model(model))
    finally:
        torch.set_default_dtype(previous)
    exact_buffers = dict(exact.named_buffers())
    largest_change = 0.0
    for name, buffer in model.named_buffers():
        local_layer = name.startswith(
            ("radial_embedding.", "interactions.", "products.")
        )
        if not local_layer or not any(part in name for part in _DERIVED_CONSTANTS):
            continue
        exact_buffer = exact_buffers[name].to(buffer)
        largest_change = max(largest_change, float((buffer - exact_buffer).abs().max()))
        buffer.copy_(exact_buffer)
    return largest_change


def reference_node_features(
    model_path: Path, structures: list[Atoms], *, exact_constants: bool
) -> list[torch.Tensor]:
    """The node features the full mace-torch model returns (its own radius graph),
    per structure, in float64 on the CPU; with ``exact_constants`` its derived
    constants computed in float64 (:func:`recompute_derived_constants`)."""
    from mace.calculators import MACECalculator

    calculator = MACECalculator(
        model_paths=str(model_path),
        device="cpu",
        default_dtype="float64",
        enable_cueq=False,
    )
    model: MaceModule = calculator.models[0]
    if exact_constants:
        recompute_derived_constants(model)
    captured: list[torch.Tensor] = []
    handle = model.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output["node_feats"].detach())
    )
    try:
        for atoms in structures:
            calculator.get_descriptors(atoms, invariants_only=False)
    finally:
        handle.remove()
    return captured


def featurizer_node_features(
    directory: Path, structures: list[Atoms]
) -> list[torch.Tensor]:
    """The exported featurizer's node features, per structure, float64, CPU."""
    featurizer = load_featurizer(
        directory, device=torch.device("cpu"), dtype=torch.float64, use_kernels=False
    )
    batch = MoleculeCollator(cutoff=featurizer.r_max)(
        [
            Sample(
                atomic_positions=torch.tensor(atoms.positions, dtype=torch.float64),
                atomic_numbers=torch.tensor(atoms.numbers),
                total_charge=torch.tensor(0.0),
                multiplicity=torch.tensor(1.0),
            )
            for atoms in structures
        ]
    )
    assert batch.atomic_numbers is not None and batch.atomic_positions is not None
    assert batch.edge_index is not None
    features = featurizer(
        batch.atomic_numbers, batch.atomic_positions, batch.edge_index
    )
    return list(features.split([len(atoms) for atoms in structures]))


def largest_relative_difference(
    features: list[torch.Tensor], references: list[torch.Tensor]
) -> float:
    return max(
        float((feature - reference).abs().max() / reference.abs().max())
        for feature, reference in zip(features, references, strict=True)
    )


def export_featurizer(model_path: Path, output_directory: Path) -> FeaturizerExport:
    """Write the featurizer of the model in ``model_path`` to ``output_directory``
    (which must not exist yet), after checking it against the model.

    Raises:
        ValueError: for a model the featurizer does not support.
        RuntimeError: if the exported features differ from the model's.
    """
    from mace.cli.convert_e3nn_cueq import run as run_e3nn_to_cueq
    from mace.tools.compile import disable_e3nn_codegen

    model_path = Path(model_path)
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"{output_directory} exists")
    model = load_model(model_path)
    _edge_vector_order(model)
    with disable_e3nn_codegen():
        converted = run_e3nn_to_cueq(model, device="cpu", layout="mul_ir")
    converted = converted.double().eval()
    config = featurizer_config(model, converted, model_path)
    weights = featurizer_weights(model, converted, config)

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_directory.parent) as staging:
        staging_directory = Path(staging) / output_directory.name
        staging_directory.mkdir()
        write_model(staging_directory / CONFIG_FILENAME, config)
        torch.save(weights, staging_directory / WEIGHTS_FILENAME)
        structures = [
            atoms
            for atoms in check_molecules()
            if set(atoms.numbers) <= set(config.atomic_numbers)
        ]
        features = featurizer_node_features(staging_directory, structures)
        difference = largest_relative_difference(
            features,
            reference_node_features(model_path, structures, exact_constants=True),
        )
        if not difference < CHECK_TOLERANCE:
            raise RuntimeError(
                f"the exported featurizer's features differ from the model's by "
                f"{difference:.2e} (relative), more than {CHECK_TOLERANCE}"
            )
        stored_constants_difference = largest_relative_difference(
            features,
            reference_node_features(model_path, structures, exact_constants=False),
        )
        os.replace(staging_directory, output_directory)
    print(
        f"exported {model_path.name} to {output_directory}: features equal the "
        f"model's to {difference:.1e} (relative, float64; "
        f"{stored_constants_difference:.1e} to the model with its stored "
        "constants)"
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_path", type=Path, help="a mace-torch model file")
    parser.add_argument("output_directory", type=Path)
    arguments = parser.parse_args()
    export_featurizer(arguments.model_path, arguments.output_directory)


if __name__ == "__main__":
    main()
