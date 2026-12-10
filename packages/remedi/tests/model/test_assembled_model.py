"""End-to-end checks of the assembled Rem3Di encoder with on-the-fly MACE.

Uses MACE-OFF23 medium (exported; ``mace_off_featurizer_directory``) on the CPU:
the descriptor is rotation invariant, the
chiral (pseudoscalar) embedding flips sign under a mirror image, and a
molecule's descriptor does not depend on what it is batched with.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from ase import Atoms
from ase.build import molecule
from scipy.spatial.transform import Rotation

from remedi.configuration.architecture_config import EncoderOnlyArchitectureConfig
from remedi.embedding.calculator import RemediCalculator
from remedi.model.checkpoint import ARCHITECTURE_FILENAME, save_checkpoint
from remedi.model.featurizer import MaceFeaturizer, pad_molecules
from remedi.model.pair_block import PairTransition
from remedi.model.preprocessing.invariant_statistics import (
    ensure_invariant_statistics,
)
from remedi.model.preprocessing.preprocessing import PreprocessorWithAtomicEmbedding
from remedi.training.data.sample import Sample
from remedi_data.yaml_io import yaml_text

# Exporting MACE-OFF23 medium and building a featurizer take tens of seconds on
# the CPU (cuequivariance's naive method).
pytestmark = pytest.mark.slow

# CHFClBr: a single stereocentre, so its mirror image is the other enantiomer.
CHIRAL_MOLECULE = Atoms(
    "CHFClBr",
    positions=[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.03, 0.0, -0.36],
        [-0.51, -0.89, -0.6],
        [-0.52, 0.95, -0.66],
    ],
)


def _architecture(
    model_path: Path, dtype: str = "float32"
) -> EncoderOnlyArchitectureConfig:
    return EncoderOnlyArchitectureConfig.model_validate(
        {
            "mace_config": {
                "model_path": str(model_path),
                "device": "cpu",
                "dtype": dtype,
                "enable_cueq": False,
            },
            "embedding_preprocess_config": {
                "pseudoscalars": True,
                "pseudoscalar_dimension": 8,
                "chiral_embedding_dimension": 8,
                "mace_layer_indices": [0],
            },
            "encoder_config": {
                "N_layers": 2,
                "embedding_dimension": 32,
                "attention_layer_config": {
                    "num_heads": 2,
                    "dim_feedforward": 32,
                    "dropout": 0.0,
                },
            },
            "global_aggregator_config": {
                "aggregator_config": {
                    "kind": "pma_attention",
                    "head_dim": 4,
                    "num_heads": 2,
                    "num_seeds": 3,
                },
                "output_dim": 16,
            },
            "positional_encoding_config": {
                "N_radial_basis_functions": 8,
                "distance_cutoff": 5.0,
                "d_projection": 8,
            },
        }
    )


@pytest.fixture(scope="module")
def mace_off_medium(mace_off_featurizer_directory: Path) -> Path:
    return mace_off_featurizer_directory


@pytest.fixture(scope="module")
def architecture(mace_off_medium: Path) -> EncoderOnlyArchitectureConfig:
    return _architecture(mace_off_medium)


def _build_with_statistics(architecture: EncoderOnlyArchitectureConfig):
    """The model with its invariant normalisation statistics estimated from a
    few molecules, as the training scripts do before training: the precomputed
    normalisation refuses to run without them."""
    built = architecture.build()
    batch = built.preprocessor.molecule_collator()(
        [
            _sample(CHIRAL_MOLECULE),
            _sample(molecule("CH3CH2OH")),
            _sample(molecule("H2O")),
        ]
    )
    ensure_invariant_statistics(
        built.preprocessor, [batch], max_batches=1, device="cpu"
    )
    return built


@pytest.fixture(scope="module")
def float64_model(mace_off_medium: Path):
    """The model with float64 MACE (the trained preprocessing stays float32)."""
    torch.manual_seed(0)
    return _build_with_statistics(
        _architecture(mace_off_medium, dtype="float64")
    ).eval()


@pytest.fixture(scope="module")
def model(architecture):
    torch.manual_seed(0)
    built = _build_with_statistics(architecture)
    # The pair bias and the pair transition output are zero-initialised;
    # randomise them so the pair representation actually reaches the descriptor.
    for module in built.modules():
        if hasattr(module, "pair2bias"):
            torch.nn.init.normal_(module.pair2bias.weight)
        if isinstance(module, PairTransition):
            torch.nn.init.normal_(module.proj_out.weight)
    return built.eval()


def _sample(atoms: Atoms, positions: np.ndarray | None = None) -> Sample:
    coordinates = atoms.get_positions() if positions is None else positions
    return Sample(
        atomic_positions=torch.tensor(coordinates, dtype=torch.float32),
        atomic_numbers=torch.tensor(atoms.get_atomic_numbers()),
        total_charge=torch.tensor(0.0),
        multiplicity=torch.tensor(1.0),
    )


def _descriptors(model, samples: list[Sample]) -> torch.Tensor:
    with torch.no_grad():
        return model(
            model.preprocessor.molecule_collator()(samples)
        ).molecular_descriptor.flat


def _chiral_embeddings(model, samples: list[Sample]) -> torch.Tensor:
    with torch.no_grad():
        preprocessed = model.preprocessor(
            model.preprocessor.molecule_collator()(samples)
        )
    assert preprocessed.chiral_embeddings is not None
    return preprocessed.chiral_embeddings


def test_descriptor_is_rotation_invariant(model):
    positions = CHIRAL_MOLECULE.get_positions()
    rotation = Rotation.random(random_state=1).as_matrix()
    reference = _descriptors(model, [_sample(CHIRAL_MOLECULE)])
    rotated = _descriptors(model, [_sample(CHIRAL_MOLECULE, positions @ rotation.T)])
    assert reference.abs().max() > 1e-2
    torch.testing.assert_close(rotated, reference, atol=1e-4, rtol=1e-4)


def test_mirror_image_flips_the_chiral_embedding(model):
    positions = CHIRAL_MOLECULE.get_positions()
    mirrored = positions * np.array([1.0, 1.0, -1.0])
    original = _chiral_embeddings(model, [_sample(CHIRAL_MOLECULE)])[0]
    mirror = _chiral_embeddings(model, [_sample(CHIRAL_MOLECULE, mirrored)])[0]
    assert original.abs().max() > 1e-3
    torch.testing.assert_close(mirror, -original, atol=1e-5, rtol=1e-4)
    # The descriptor tells the enantiomers apart.
    assert not torch.allclose(
        _descriptors(model, [_sample(CHIRAL_MOLECULE, mirrored)]),
        _descriptors(model, [_sample(CHIRAL_MOLECULE)]),
        atol=1e-4,
    )


def _chiral_embedding_in(atomic_preprocessor, features, padding_mask, dtype):
    """The chiral embedding with the whole chiral path (normalisation, RMS norm,
    tensor products, LayerNorm, gate, projection) in ``dtype``."""
    module = copy.deepcopy(atomic_preprocessor).to(dtype)
    with torch.no_grad():
        embeddings = module._select_layers(features).to(dtype)
        invariants, equivariants = module._split_invariants_equivariants(embeddings)
        return module.chiral_embedding_model(
            module.invariant_normalization(invariants, padding_mask),
            module.equivariant_rms_norm(equivariants, padding_mask),
            padding_mask,
        )


def test_float32_chiral_embedding_matches_float64(float64_model):
    """The atomic preprocessor runs in float32: its chiral embedding stays within
    1e-5 of the float64 one on float64 MACE features (float32 MACE features
    themselves differ by ~5e-6)."""
    preprocessor = float64_model.preprocessor
    assert isinstance(preprocessor, PreprocessorWithAtomicEmbedding)
    batch = preprocessor.molecule_collator()(
        [_sample(CHIRAL_MOLECULE), _sample(molecule("CH3CH2OH"))]
    )
    with torch.no_grad():
        molecules = pad_molecules(batch, preprocessor.atom_features(batch))
    features = molecules.features
    mask = molecules.padding_mask
    float64 = _chiral_embedding_in(
        preprocessor.atomic_preprocessor, features, mask, torch.float64
    )
    float32 = _chiral_embedding_in(
        preprocessor.atomic_preprocessor, features, mask, torch.float32
    )
    real = ~mask
    assert float64[real].abs().max() > 1e-3
    relative = (float32 - float64)[real].norm() / float64[real].norm()
    assert relative < 1e-5


def test_descriptor_is_batch_independent(model):
    # C60 pads the batch beyond 25 atoms (where cdist's matmul path kicked in)
    # and its coordinates are far from those of the small molecule.
    alone = _descriptors(model, [_sample(CHIRAL_MOLECULE)])[0]
    water = molecule("H2O")
    buckyball = molecule("C60")
    buckyball.translate([40.0, -30.0, 50.0])
    after_small = _descriptors(model, [_sample(water), _sample(CHIRAL_MOLECULE)])[1]
    before_large = _descriptors(model, [_sample(CHIRAL_MOLECULE), _sample(buckyball)])[
        0
    ]
    torch.testing.assert_close(after_small, alone, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(before_large, alone, atol=1e-5, rtol=1e-4)


def test_float64_mace_runs(float64_model):
    # Regression: build() cast the whole model with .float(), including MACE,
    # whose input dtype then no longer matched.
    model = float64_model
    assert model.preprocessor.mace_featurizer.dtype == torch.float64
    # Only MACE runs in float64; the trained preprocessing is float32.
    assert {
        parameter.dtype
        for parameter in model.preprocessor.atomic_preprocessor.parameters()
    } <= {torch.float32}
    assert {
        buffer.dtype
        for buffer in model.preprocessor.atomic_preprocessor.buffers()
        if buffer.is_floating_point()
    } == {torch.float32}
    descriptors = _descriptors(
        model, [_sample(molecule("CH3CHO")), _sample(molecule("H2O"))]
    )
    assert descriptors.shape == (2, 3 * 16)
    assert torch.isfinite(descriptors).all()


def test_calculator_runs_mace_on_the_requested_device(
    tmp_path, architecture, model, mace_off_medium: Path
):
    # Regression: RemediConfig.device never reached MACE (built on the yaml's
    # training device), and the yaml's machine-specific MACE path was loaded
    # before the mace_model_path override was applied.
    data = architecture.model_dump(mode="json")
    data["mace_config"]["device"] = "cuda"
    data["mace_config"]["enable_cueq"] = True
    data["mace_config"]["model_path"] = "/nonexistent/mace_off23_medium"
    (tmp_path / ARCHITECTURE_FILENAME).write_text(yaml.safe_dump(data))
    save_checkpoint(model, tmp_path)

    calculator = RemediCalculator(
        model_dir=tmp_path, device="cpu", mace_model_path=mace_off_medium
    )
    embedded = calculator.embed_atoms([CHIRAL_MOLECULE])

    assert calculator._model is not None
    featurizer = calculator._model.preprocessor.mace_featurizer
    assert isinstance(featurizer, MaceFeaturizer)
    assert next(featurizer.parameters()).device.type == "cpu"
    assert not featurizer.use_kernels  # cuequivariance's naive method on the CPU
    np.testing.assert_allclose(
        embedded, _descriptors(model, [_sample(CHIRAL_MOLECULE)]).numpy(), atol=1e-5
    )


def test_architecture_yaml_roundtrip_is_loadable(architecture):
    reloaded = EncoderOnlyArchitectureConfig.model_validate(
        yaml.safe_load(yaml_text(architecture.model_dump(mode="json")))
    )
    assert reloaded.dimensions == architecture.dimensions


def test_mean_raw_invariants_average_each_molecules_atoms(model):
    """The mean-pooled MACE baseline: per molecule, the mean of its atoms'
    selected raw invariants, independent of the batch it is in."""
    water = molecule("H2O")
    collate_molecules = model.preprocessor.molecule_collator()
    batch = collate_molecules([_sample(water), _sample(CHIRAL_MOLECULE)])
    with torch.no_grad():
        pooled = model.preprocessor.mean_raw_invariants(batch)
        atoms = model.preprocessor.raw_invariants(batch)
        alone = model.preprocessor.mean_raw_invariants(
            collate_molecules([_sample(CHIRAL_MOLECULE)])
        )
    water_atoms = len(water)
    assert pooled.shape == (2, atoms.shape[-1])
    torch.testing.assert_close(pooled[0], atoms[:water_atoms].mean(dim=0))
    torch.testing.assert_close(pooled[1], atoms[water_atoms:].mean(dim=0))
    torch.testing.assert_close(alone[0], pooled[1], atol=1e-5, rtol=1e-4)
