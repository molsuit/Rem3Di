"""The MACE featurizer against the full MACE model it is lifted from.

MACE-OFF23 medium on the CPU in float64 (cuequivariance's naive method): the
exported featurizer's node features on the collated flat batch and its neighbour
list equal the full mace-torch model's own (radius graph, readouts and all), also for
atoms without neighbours and molecules with pairs beyond the cutoff, and do not depend
on batching or on the compute layout. With cuequivariance's kernels (CUDA only) the
featurizer compiles into one graph that serves further shapes and pair counts without
recompiling.

The reference values come from mace-torch (the mace group): those tests, and the
export, skip without it. The featurizer itself needs only the exported directory
(``MACE_OFF_FEATURIZER_PATH`` or an export in the session; see ``conftest.py``).
MACE-POLAR-1-M runs only with RUN_POLAR_TESTS=1.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from ase import Atoms
from ase.build import molecule

from remedi.configuration.mace_config import MaceConfig
from remedi.model.featurizer import (
    MaceFeaturizer,
    featurizer_identity,
    load_featurizer,
    pad_molecules,
    read_featurizer_export,
)
from remedi.model.featurizer.export_format import read_featurizer_state
from remedi.model.portable import WEIGHTS_FILENAME, write_featurizer
from remedi.training.data.sample import MoleculeCollator, Sample

# Exporting and building a featurizer take tens of seconds on the CPU
# (cuequivariance's naive method); mace-torch alone takes seconds to import.
pytestmark = pytest.mark.slow

# A peptide of 79 atoms (with hydrogens), embedded by RDKit: a large molecule.
LARGE_MOLECULE_SMILES = (
    "NCC(=O)N[C@@H](CO)C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CC(C)C)C(=O)O"
)


def _large_molecule() -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    rdkit_molecule = Chem.AddHs(Chem.MolFromSmiles(LARGE_MOLECULE_SMILES))
    if rdDistGeom.EmbedMolecule(rdkit_molecule, randomSeed=0) != 0:
        raise RuntimeError("RDKit could not embed the large test molecule")
    return Atoms(
        numbers=[atom.GetAtomicNum() for atom in rdkit_molecule.GetAtoms()],
        positions=rdkit_molecule.GetConformer().GetPositions(),
    )


def _molecules() -> list[Atoms]:
    """Small molecules, C60 and a peptide, whose atoms are up to 7 A and more apart
    (beyond the cutoff of MACE-OFF, 5 A, and of MACE-POLAR, 6 A), a lone atom, and
    two waters 12 A apart (atoms without neighbours, pairs beyond the cutoff)."""
    names = ["H2O", "CH3CH2OH", "C6H6", "CH3COOH", "C60"]
    structures = [molecule(name) for name in names]
    structures.append(_large_molecule())
    structures.append(Atoms("O", positions=[[0.3, -0.2, 0.1]]))
    distant_waters = molecule("H2O") + molecule("H2O")
    distant_waters.positions[3:] += [12.0, 0.0, 0.0]
    structures.append(distant_waters)
    generator = torch.Generator().manual_seed(0)
    for atoms in structures:
        # Off the symmetric equilibrium frame, so no feature vanishes by symmetry.
        noise = torch.randn(len(atoms), 3, generator=generator, dtype=torch.float64)
        atoms.positions += 0.05 * noise.numpy()
    return structures


def _sample(atoms: Atoms) -> Sample:
    return Sample(
        atomic_positions=torch.tensor(atoms.get_positions(), dtype=torch.float64),
        atomic_numbers=torch.tensor(atoms.get_atomic_numbers()),
        total_charge=torch.tensor(0.0),
        multiplicity=torch.tensor(1.0),
    )


def _collate(featurizer: MaceFeaturizer, structures: list[Atoms]) -> Sample:
    return MoleculeCollator(cutoff=featurizer.r_max)(
        [_sample(atoms) for atoms in structures]
    )


def _flat_features(featurizer: MaceFeaturizer, batch: Sample) -> torch.Tensor:
    """The featurizer's features ``(atoms, C)`` of a collated batch."""
    assert batch.atomic_numbers is not None and batch.atomic_positions is not None
    assert batch.edge_index is not None
    return featurizer(batch.atomic_numbers, batch.atomic_positions, batch.edge_index)


def _featurize(
    featurizer: MaceFeaturizer, structures: list[Atoms]
) -> list[torch.Tensor]:
    """The featurizer's features of each structure, ``(atoms, C)``, on the CPU."""
    batch = _collate(featurizer, structures)
    batch.to_(next(featurizer.parameters()).device)
    features = _flat_features(featurizer, batch).cpu()
    return list(features.split([len(atoms) for atoms in structures]))


def _relative_differences(
    features: list[torch.Tensor], references: list[torch.Tensor]
) -> list[float]:
    differences = []
    for feature, reference in zip(features, references, strict=True):
        assert feature.shape == reference.shape
        scale = reference.abs().max()
        if scale == 0:  # a lone atom of a model without residual first layer
            assert torch.equal(feature, reference)
            differences.append(0.0)
            continue
        differences.append(float((feature - reference).abs().max() / scale))
    return differences


def _assert_matches(
    features: list[torch.Tensor], references: list[torch.Tensor], tolerance: float
) -> None:
    assert max(_relative_differences(features, references)) < tolerance


def _config(directory: Path, **overrides) -> MaceConfig:
    settings = {
        "model_path": directory,
        "device": "cpu",
        "dtype": "float64",
        "enable_cueq": False,
    }
    settings.update(overrides)
    return MaceConfig.model_validate(settings)


@pytest.fixture(scope="module")
def structures() -> list[Atoms]:
    return _molecules()


@pytest.fixture(scope="module")
def mace_off_references(
    export_module, structures, mace_off_medium_model: Path
) -> list[torch.Tensor]:
    """The full MACE-OFF23 medium model's node features (a float64 model: its
    stored constants are exact)."""
    if not mace_off_medium_model.exists():
        pytest.skip(f"{mace_off_medium_model} is missing")
    return export_module.reference_node_features(
        mace_off_medium_model, structures, exact_constants=False
    )


@pytest.fixture(scope="module")
def mace_off_featurizer(mace_off_featurizer_directory: Path) -> MaceFeaturizer:
    return _config(mace_off_featurizer_directory).build_featurizer()


# ---------------------------------------------------------------- padding


def test_padded_features_equal_the_flat_features_and_vanish_on_padding(
    mace_off_featurizer, structures
):
    batch = _collate(mace_off_featurizer, structures)
    features = _flat_features(mace_off_featurizer, batch)
    molecules = pad_molecules(batch, features, pad_multiple=8)
    assert molecules.features.shape[1] % 8 == 0
    assert molecules.padding_mask.any()
    assert torch.equal(molecules.features[~molecules.padding_mask], features)
    assert not molecules.features[molecules.padding_mask].any()


# ---------------------------------------------------------------- MACE-OFF, CPU


def test_featurizer_matches_the_full_model(
    mace_off_featurizer, mace_off_references, structures
):
    assert not mace_off_featurizer.permute_edge_vectors
    for atoms in structures[-4:]:  # C60, the peptide, the distant waters
        if len(atoms) > 1:
            distances = torch.cdist(*(2 * [torch.tensor(atoms.positions)]))
            assert (distances > mace_off_featurizer.r_max).any()
    features = _featurize(mace_off_featurizer, structures)
    _assert_matches(features, mace_off_references, tolerance=1e-12)


def test_featurizer_does_not_depend_on_batching(mace_off_featurizer, structures):
    batched = _featurize(mace_off_featurizer, structures)
    for atoms, in_batch in zip(structures, batched, strict=True):
        alone = _featurize(mace_off_featurizer, [atoms])[0]
        torch.testing.assert_close(in_batch, alone, rtol=1e-12, atol=1e-12)


def test_compute_layouts_give_the_same_features(
    mace_off_featurizer, mace_off_featurizer_directory, structures
):
    """The layout the operations compute in is internal: the features are mul_ir
    either way."""
    other_layout = "mul_ir" if mace_off_featurizer.layout == "ir_mul" else "ir_mul"
    other_featurizer = load_featurizer(
        mace_off_featurizer_directory,
        device=torch.device("cpu"),
        dtype=torch.float64,
        use_kernels=False,
        layout=other_layout,
    )
    assert other_featurizer.layout == other_layout
    _assert_matches(
        _featurize(other_featurizer, structures),
        _featurize(mace_off_featurizer, structures),
        tolerance=1e-12,
    )


def test_featurizer_takes_atomic_numbers_of_any_integer_dtype(
    mace_off_featurizer, structures
):
    """Regression: datasets store uint8 atomic numbers, which index as a mask."""
    batch = _collate(mace_off_featurizer, structures[:3])
    assert batch.atomic_numbers is not None
    expected = _flat_features(mace_off_featurizer, batch)
    batch.atomic_numbers = batch.atomic_numbers.to(torch.uint8)
    torch.testing.assert_close(
        _flat_features(mace_off_featurizer, batch), expected, rtol=0.0, atol=0.0
    )


def _lone_atom_batches(structures: list[Atoms]) -> list[list[int]]:
    """Batches (structure indices) of few atoms and pairs: one lone atom (one atom,
    no pairs), two lone atoms (no pairs), and a lone atom with the distant waters."""
    lone_atom = len(structures) - 2
    distant_waters = len(structures) - 1
    assert len(structures[lone_atom]) == 1
    return [[lone_atom], [lone_atom, lone_atom], [lone_atom, distant_waters]]


def test_featurizer_handles_lone_atoms_and_batches_without_pairs(
    mace_off_featurizer, mace_off_references, structures
):
    batches = _lone_atom_batches(structures)
    for indices in batches:
        batch_structures = [structures[index] for index in indices]
        batch = _collate(mace_off_featurizer, batch_structures)
        assert batch.edge_index is not None
        assert (batch.edge_index.shape[1] == 0) == (indices != batches[-1])
        features = _featurize(mace_off_featurizer, batch_structures)
        assert all(torch.isfinite(feature).all() for feature in features)
        _assert_matches(
            features, [mace_off_references[index] for index in indices], 1e-12
        )


def test_featurizer_stays_frozen_when_its_owner_trains(mace_off_featurizer):
    owner = torch.nn.Sequential(mace_off_featurizer, torch.nn.Linear(2, 2))
    owner.train()
    assert not any(module.training for module in mace_off_featurizer.modules())
    assert owner[1].training
    assert not any(
        parameter.requires_grad for parameter in mace_off_featurizer.parameters()
    )


def test_featurizer_stays_in_float32_under_autocast(mace_off_featurizer, structures):
    """The trained modules may run under bfloat16 autocast; MACE never does."""
    batch = _collate(mace_off_featurizer, structures[:2])
    expected = _flat_features(mace_off_featurizer, batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features = _flat_features(mace_off_featurizer, batch)
    assert features.dtype == expected.dtype == mace_off_featurizer.dtype
    torch.testing.assert_close(features, expected, rtol=0.0, atol=0.0)


def test_float32_featurizer_refuses_tf32_matmuls(
    mace_off_featurizer_directory, structures
):
    featurizer = _config(
        mace_off_featurizer_directory, dtype="float32"
    ).build_featurizer()
    assert featurizer.dtype == torch.float32
    batch = _collate(featurizer, structures[:1])
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.raises(RuntimeError, match="full float32 matmuls"):
            _flat_features(featurizer, batch)
    finally:
        torch.set_float32_matmul_precision(previous)


def test_featurizer_rejects_unknown_elements(mace_off_featurizer):
    helium = Atoms("CHe", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    batch = _collate(mace_off_featurizer, [helium])
    with pytest.raises(RuntimeError, match="element"):
        _flat_features(mace_off_featurizer, batch)


def test_featurizer_compiles_only_with_kernels(mace_off_featurizer):
    with pytest.raises(ValueError, match="kernels"):
        mace_off_featurizer.compile_features()


@pytest.mark.gpu
@pytest.mark.usefixtures("inductor_compiler")
def test_compiled_featurizer_is_one_graph_for_every_shape(
    mace_off_featurizer_directory, mace_off_references, structures
):
    """With cuequivariance's kernels, float64 on CUDA, against the full model."""
    featurizer = _config(
        mace_off_featurizer_directory, device="cuda", enable_cueq=True
    ).build_featurizer()
    featurizer.compile_features()
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    with torch._dynamo.config.patch(
        recompile_limit=1, fail_on_recompile_limit_hit=True
    ):
        _assert_matches(
            _featurize(featurizer, structures), mace_off_references, tolerance=1e-10
        )
        # Fewer molecules, other atom and pair counts: the same graph.
        _assert_matches(
            _featurize(featurizer, structures[1:4]),
            mace_off_references[1:4],
            tolerance=1e-10,
        )
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1
    # Batches with 0 or 1 atoms or pairs may compile one more graph each (dynamo
    # specialises sizes 0 and 1): here one atom without pairs and two atoms without
    # pairs. They too match the full model.
    for indices in _lone_atom_batches(structures):
        features = _featurize(featurizer, [structures[index] for index in indices])
        assert all(torch.isfinite(feature).all() for feature in features)
        _assert_matches(
            features, [mace_off_references[index] for index in indices], 1e-10
        )
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] <= 3


# ---------------------------------------------------------------- the export


def test_export_reads_back_with_the_model_settings(mace_off_featurizer_directory):
    export = read_featurizer_export(mace_off_featurizer_directory)
    assert export.r_max == 5.0
    assert export.edge_vector_order == "xyz"
    assert [layer.kind for layer in export.layers] == [
        "real_agnostic",
        "real_agnostic_residual",
    ]
    assert export.per_layer_irreps == ["128x0e+128x1o", "128x0e"]
    config = _config(mace_off_featurizer_directory)
    assert [str(irreps) for irreps in config.get_per_layer_irreps()] == (
        export.per_layer_irreps
    )
    assert config.r_max == 5.0


def test_loading_rejects_weights_that_do_not_fit(
    mace_off_featurizer_directory, tmp_path
):
    broken = tmp_path / "featurizer"
    broken.mkdir()
    source = read_featurizer_state(mace_off_featurizer_directory)
    weights = source.weights
    weights["interactions.0.unknown"] = weights.pop("interactions.0.linear.weight")
    write_featurizer(broken, source.config, weights)
    with pytest.raises(RuntimeError, match=r"unexpected \['interactions.0.unknown'\]"):
        _config(broken).build_featurizer()
    assert featurizer_identity(broken) != featurizer_identity(
        mace_off_featurizer_directory
    )
    (broken / WEIGHTS_FILENAME).unlink()
    with pytest.raises(FileNotFoundError, match=r"weights\.safetensors"):
        _config(broken).build_featurizer()


class _ChargeAndSpinModel(torch.nn.Module):
    """Stands in for MACE-OMOL: a model with a joint charge and spin embedding."""

    def __init__(self) -> None:
        super().__init__()
        self.joint_embedding = torch.nn.Identity()


def test_export_rejects_unsupported_models(export_module):
    with pytest.raises(ValueError, match="charge and spin"):
        export_module._edge_vector_order(_ChargeAndSpinModel())
    with pytest.raises(ValueError, match="does not support Linear"):
        export_module._edge_vector_order(torch.nn.Linear(2, 2))


def test_export_refuses_an_existing_directory(
    export_module, tmp_path, mace_off_medium_model: Path
):
    with pytest.raises(FileExistsError):
        export_module.export_featurizer(mace_off_medium_model, tmp_path)


# ---------------------------------------------------------------- MACE-POLAR


def test_polar_featurizer_matches_the_full_model(
    export_module, mace_polar_featurizer_directory, structures, mace_polar_model: Path
):
    """To 1e-12 against the full model with its derived constants (Bessel basis,
    Wigner 3j, symmetric-contraction basis) computed in float64; MACE-POLAR-1-M
    stores them rounded to float32, which moves its float64 features by ~1e-7."""
    featurizer = _config(mace_polar_featurizer_directory).build_featurizer()
    assert featurizer.permute_edge_vectors
    features = _featurize(featurizer, structures)
    exact = export_module.reference_node_features(
        mace_polar_model, structures, exact_constants=True
    )
    _assert_matches(features, exact, tolerance=1e-12)
    stored = export_module.reference_node_features(
        mace_polar_model, structures, exact_constants=False
    )
    assert 1e-9 < max(_relative_differences(features, stored)) < 1e-6


# ---------------------------------------------------------------- cuequivariance


def _kernels_against_naive(directory: Path, structures: list[Atoms]) -> None:
    """Compiled with cuequivariance's kernels against the naive method, both float32
    on CUDA."""
    naive_features = _featurize(
        _config(directory, device="cuda", dtype="float32").build_featurizer(),
        structures,
    )
    featurizer = _config(
        directory, device="cuda", dtype="float32", enable_cueq=True
    ).build_featurizer()
    featurizer.compile_features()
    torch._dynamo.reset()
    with torch._dynamo.config.patch(
        recompile_limit=1, fail_on_recompile_limit_hit=True
    ):
        kernel_features = _featurize(featurizer, structures)
        _featurize(featurizer, structures[1:4])
    _assert_matches(kernel_features, naive_features, tolerance=1e-4)
    for indices in _lone_atom_batches(structures):
        features = _featurize(featurizer, [structures[index] for index in indices])
        assert all(torch.isfinite(feature).all() for feature in features)
        _assert_matches(features, [naive_features[index] for index in indices], 1e-4)


@pytest.mark.gpu
@pytest.mark.usefixtures("inductor_compiler")
def test_compiled_kernel_featurizer_matches_the_naive_one(
    mace_off_featurizer_directory, structures
):
    _kernels_against_naive(mace_off_featurizer_directory, structures)


@pytest.mark.gpu
@pytest.mark.usefixtures("inductor_compiler")
def test_compiled_kernel_polar_featurizer_matches_the_naive_one(
    mace_polar_featurizer_directory, structures
):
    _kernels_against_naive(mace_polar_featurizer_directory, structures)
