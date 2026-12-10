"""The calculator on an exported model: it reproduces the training model, in
input order, whatever the batches, for datasets and for lists of atoms."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule

from remedi.inference import (
    ExportedModel,
    InferenceSettings,
    NonFiniteDescriptorError,
    RemediCalculator,
    compiled_graph_count,
)
from remedi.inference import calculator as calculator_module
from remedi.inference.export import atoms_sample
from remedi_data.dataset import Dataset
from remedi_testing import TrainingRun
from testing import ACHIRAL_TEN_SMILES, embed_frame, write_small_dataset

# The featurizer of MACE-OFF23 medium takes tens of seconds to build on the CPU.
pytestmark = pytest.mark.slow

EAGER = InferenceSettings(device="cpu", compile=False, loader_workers=0)
MOLECULES = ("C6H6", "H2O", "CH3CH2OH", "NH3", "CH3CHO", "CH4", "CH3CONH2")
TOLERANCE = 1e-5


def _atoms() -> list[Atoms]:
    return [molecule(name) for name in MOLECULES]


@pytest.fixture(scope="module")
def calculator(exported: ExportedModel) -> RemediCalculator:
    return RemediCalculator(exported, EAGER)


def _one_by_one(training_run: TrainingRun, atoms: list[Atoms]) -> np.ndarray:
    """The training model's descriptors, each molecule in a batch of its own."""
    model = training_run.model
    collate = model.preprocessor.molecule_collator()
    with torch.no_grad():
        rows = [
            model(collate([atoms_sample(one, 0.0, 1.0)])).molecular_descriptor.flat
            for one in atoms
        ]
    return torch.cat(rows).numpy()


def test_the_calculator_reproduces_the_training_model_in_input_order(
    calculator: RemediCalculator, training_run: TrainingRun
) -> None:
    atoms = _atoms()
    embedded = calculator.embed_atoms(atoms)
    assert embedded.shape == (len(atoms), 48) and embedded.dtype == np.float32
    np.testing.assert_allclose(
        embedded, _one_by_one(training_run, atoms), atol=TOLERANCE
    )
    # Distinct molecules, so a row in the wrong place would show.
    assert not np.allclose(embedded[0], embedded[1], atol=1e-3)


def test_the_order_of_the_input_only_permutes_the_rows(
    calculator: RemediCalculator,
) -> None:
    atoms = _atoms()
    order = np.random.default_rng(0).permutation(len(atoms))
    np.testing.assert_allclose(
        calculator.embed_atoms([atoms[index] for index in order]),
        calculator.embed_atoms(atoms)[order],
        atol=TOLERANCE,
    )


@pytest.mark.parametrize("budget", [1, 12, 30])
def test_the_atom_budget_does_not_change_the_descriptors(
    exported: ExportedModel, calculator: RemediCalculator, budget: int
) -> None:
    """A budget of one atom makes every molecule a batch of its own."""
    small = RemediCalculator(
        exported, EAGER.model_copy(update={"maximum_atoms_per_batch": budget})
    )
    with pytest.warns() if budget < 12 else _no_warning():
        embedded = small.embed_atoms(_atoms())
    np.testing.assert_allclose(
        embedded, calculator.embed_atoms(_atoms()), atol=TOLERANCE
    )


class _no_warning:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *error) -> None:
        return None


@pytest.mark.parametrize("loader_workers", [0, 2])
def test_a_dataset_and_its_structures_as_atoms_agree(
    exported: ExportedModel,
    calculator: RemediCalculator,
    tmp_path: Path,
    loader_workers: int,
) -> None:
    structures = [embed_frame(smiles) for smiles in ACHIRAL_TEN_SMILES]
    dataset_directory = write_small_dataset(
        tmp_path,
        dataset_id="ten",
        labels=[],
        metrics=None,
        targets=None,
        structures=structures,
    )
    from_dataset = RemediCalculator(
        exported,
        EAGER.model_copy(
            # A small budget, so that there are batches enough for the workers.
            update={"loader_workers": loader_workers, "maximum_atoms_per_batch": 20}
        ),
    ).embed_dataset(Dataset.open(dataset_directory))
    np.testing.assert_allclose(
        from_dataset, calculator.embed_atoms(structures), atol=TOLERANCE
    )


def test_the_mace_mean_output_is_the_pooled_invariants(
    calculator: RemediCalculator, training_run: TrainingRun
) -> None:
    atoms = _atoms()
    preprocessor = training_run.model.preprocessor
    batch = preprocessor.molecule_collator()(
        [atoms_sample(one, 0.0, 1.0) for one in atoms]
    )
    with torch.no_grad():
        expected = preprocessor.mean_raw_invariants(batch).numpy()
    embedded = calculator.embed_atoms(atoms, output="mace_mean")
    assert embedded.shape == (len(atoms), calculator.dimension("mace_mean"))
    np.testing.assert_allclose(embedded, expected, rtol=1e-5, atol=1e-5)


def test_no_structures_give_no_rows(calculator: RemediCalculator) -> None:
    assert calculator.embed_atoms([]).shape == (0, 48)


def test_a_non_finite_descriptor_is_an_error(
    calculator: RemediCalculator, monkeypatch: pytest.MonkeyPatch
) -> None:
    forward = calculator._forward

    def poisoned(batch, output):
        values = forward(batch, output)
        values[0, 0] = np.nan
        return values

    monkeypatch.setattr(calculator, "_forward", poisoned)
    with pytest.raises(NonFiniteDescriptorError, match="non-finite descriptor"):
        calculator.embed_atoms(_atoms())


def test_a_batch_that_does_not_fit_is_retried_in_halves(
    calculator: RemediCalculator, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = calculator.embed_atoms(_atoms())
    forward = calculator._forward
    sizes = []

    def small_memory(batch, output):
        molecules = int(batch.padding_mask.shape[0])
        sizes.append(molecules)
        if molecules == len(MOLECULES):
            raise torch.OutOfMemoryError("stand-in")
        return forward(batch, output)

    monkeypatch.setattr(calculator, "_forward", small_memory)
    np.testing.assert_allclose(
        calculator.embed_atoms(_atoms()), expected, atol=TOLERANCE
    )
    assert sizes == [7, 3, 4]


def test_cuda_is_not_replaced_by_the_cpu(
    exported: ExportedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requested CUDA"):
        RemediCalculator(exported, InferenceSettings())


def test_one_process_has_one_compile_cache_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # torch presets the variable to its default; a calculator's directory replaces it.
    monkeypatch.setenv(calculator_module._COMPILE_CACHE_VARIABLE, "/tmp/torch_default")
    monkeypatch.setattr(calculator_module, "_compile_cache", None)
    cpu = torch.device("cpu")
    first = calculator_module._use_compile_cache(tmp_path / "cache", cpu)
    assert first == (tmp_path / "cache" / torch.__version__ / "cpu").resolve()
    assert first.is_dir()
    assert calculator_module._use_compile_cache(tmp_path / "cache", cpu) == first
    assert os.environ[calculator_module._COMPILE_CACHE_VARIABLE] == str(first)
    with pytest.raises(RuntimeError, match="one cache directory per process"):
        calculator_module._use_compile_cache(tmp_path / "other", cpu)


@pytest.mark.usefixtures("inductor_compiler")
def test_the_compiled_calculator_agrees_and_compiles_once(
    exported: ExportedModel, calculator: RemediCalculator, tmp_path: Path
) -> None:
    """A second pass over molecules of other sizes compiles nothing."""
    compiled = RemediCalculator(
        exported,
        EAGER.model_copy(
            update={"compile": True, "compile_cache_directory": tmp_path / "cache"}
        ),
    )
    atoms = _atoms()
    np.testing.assert_allclose(
        compiled.embed_atoms(atoms[:4]), calculator.embed_atoms(atoms[:4]), atol=1e-4
    )
    graphs = compiled_graph_count()
    np.testing.assert_allclose(
        compiled.embed_atoms(atoms[4:]), calculator.embed_atoms(atoms[4:]), atol=1e-4
    )
    assert compiled_graph_count() == graphs
    assert any((tmp_path / "cache").rglob("*"))
