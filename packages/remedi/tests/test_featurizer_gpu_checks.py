"""The CPU-checkable parts of ``scripts/featurizer_gpu_checks.py``: the benchmark
times the featurizer's own features, the smoke configuration validates, and the
summary reads the files the benchmark (of this and of a baseline revision) and a run
write."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.build import molecule

from remedi.configuration.mace_config import MaceConfig
from remedi.training.data.mixture import DatasetComponent
from remedi.training.data.sample import MoleculeCollator, Sample

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "featurizer_gpu_checks.py"
MACE_OFF_MEDIUM = Path.home() / ".cache" / "mace" / "MACE-OFF23_medium.model"
# The smoke template's architecture names MACE-POLAR-1-M's irreps.
MACE_POLAR = Path(
    os.environ.get(
        "MACE_POLAR_MODEL_PATH",
        "/dais/u/wedigs/graph_electrostatics/MACE-POLAR-1-M.model",
    )
)


@pytest.fixture(scope="module")
def checks():
    specification = importlib.util.spec_from_file_location(
        "featurizer_gpu_checks", SCRIPT
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules["featurizer_gpu_checks"] = module
    specification.loader.exec_module(module)
    return module


def _sample(name: str) -> Sample:
    atoms = molecule(name)
    return Sample(
        atomic_positions=torch.tensor(atoms.get_positions(), dtype=torch.float64),
        atomic_numbers=torch.tensor(atoms.get_atomic_numbers()),
        total_charge=torch.tensor(0.0),
        multiplicity=torch.tensor(1.0),
    )


def test_benchmark_features_are_the_featurizers(checks):
    if not MACE_OFF_MEDIUM.exists():
        pytest.skip(f"{MACE_OFF_MEDIUM} is missing")
    featurizer = MaceConfig.model_validate(
        {
            "model_path": MACE_OFF_MEDIUM,
            "device": "cpu",
            "dtype": "float64",
            "enable_cueq": False,
        }
    ).build_featurizer()
    batch = MoleculeCollator(cutoff=featurizer.r_max)(
        [_sample("C60"), _sample("CH3CH2OH")]
    )
    assert batch.edge_index is not None and batch.atomic_positions is not None
    features = checks._features_function(featurizer, compiled=False)(batch)
    assert features.shape[0] == batch.atomic_positions.shape[0]
    torch.testing.assert_close(
        features,
        featurizer(batch.atomic_numbers, batch.atomic_positions, batch.edge_index),
        rtol=0.0,
        atol=0.0,
    )


def _write_benchmark(directory: Path, mode: str, value: float) -> None:
    directory.mkdir()
    record = {
        "mode": mode,
        "set": "small",
        "gpu": "test GPU",
        "median_ms": 10.0 * value,
        "peak_memory_gib": 1.0,
        "neighbor_pairs": [1000],
        "collate_ms_cpu": 5.0,
        "first_call_seconds": 1.0,
        "unique_graphs_after_timing": 1,
    }
    (directory / "timings.jsonl").write_text(json.dumps(record) + "\n")
    np.save(directory / f"features_{mode}_small.npy", np.full((3, 2), value))


def test_summary_compares_the_benchmark_with_a_baseline_and_shows_the_smoke_run(
    checks, tmp_path, capsys
):
    # The baseline is a run of an older script, whose modes were neighbor_*.
    _write_benchmark(tmp_path / "baseline", "neighbor_compiled", 1.0)
    _write_benchmark(tmp_path / "current", "compiled", 1.5)
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    (run_directory / "throughput.jsonl").write_text(
        json.dumps(
            {
                "global_step": 50,
                "step_ms": 60.0,
                "featurizer_ms": 20.0,
                "featurizer_fraction": 0.33,
            }
        )
        + "\n"
    )
    checks.summary(
        type(
            "Arguments",
            (),
            {
                "benchmark_dir": tmp_path / "current",
                "baseline_dir": tmp_path / "baseline",
                "run_directory": run_directory,
            },
        )
    )
    printed = capsys.readouterr().out
    assert "test GPU" in printed
    benchmark_row = next(
        line for line in printed.splitlines() if line.strip().startswith("small")
    )
    cells = [cell.strip() for cell in benchmark_row.split("|")]
    assert cells[1:3] == ["compiled", "15.0"]
    assert cells[8:11] == ["10.0", "1.50", "1.0"]
    assert cells[11] == "5.00e-01 (5.0e-01 rel)"
    smoke_row = printed.strip().splitlines()[-1].split("|")
    assert [cell.strip() for cell in smoke_row] == ["50", "60", "20", "0.33", "nan"]


def test_smoke_config_validates(checks, tmp_path):
    if not MACE_POLAR.exists():
        pytest.skip(f"{MACE_POLAR} is missing (set MACE_POLAR_MODEL_PATH)")
    from remedi.configuration.training_config import PretrainingConfig
    from remedi_data.yaml_io import read_model

    datasets = {}
    for name in ("pcqm4mv2", "geom_drugs"):
        datasets[name] = tmp_path / name
        datasets[name].mkdir()
    arguments = type(
        "Arguments",
        (),
        {
            "model_path": MACE_POLAR,
            "pcqm4mv2": datasets["pcqm4mv2"],
            "geom_drugs": datasets["geom_drugs"],
            "output_base": tmp_path / "runs",
            "config_dir": tmp_path / "configs",
            "num_workers": 0,
            "epochs": 3,
            "template": checks.SMOKE_TEMPLATE,
        },
    )
    checks.smoke_config(arguments)
    training = read_model(
        tmp_path / "configs" / "training_config.yaml", PretrainingConfig
    )
    assert not training.compile.enabled
    assert training.epochs == 3
    components = training.data.components
    assert all(isinstance(component, DatasetComponent) for component in components)
    assert {
        str(component.dataset)
        for component in components
        if isinstance(component, DatasetComponent)
    } == {str(path) for path in datasets.values()}
