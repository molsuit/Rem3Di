"""Shared fixtures for the remedi tests.

``inductor_compiler`` skips tests that compile with torch inductor on the CPU,
which needs gcc >= 10 (the DAIS system gcc is 7.5; ``module load gcc/15``).
Request it with ``@pytest.mark.usefixtures("inductor_compiler")`` or as a
fixture argument.

``mace_off_featurizer_directory`` and ``mace_polar_featurizer_directory`` are the
exported featurizers of MACE-OFF23 medium and MACE-POLAR-1-M: the directory named by
``MACE_OFF_FEATURIZER_PATH`` / ``MACE_POLAR_FEATURIZER_PATH``, else exported once per
session with ``scripts/export_mace_featurizer.py`` (needs mace-torch, the mace group,
and the model file). MACE-POLAR runs only with ``RUN_POLAR_TESTS=1``.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
MACE_OFF_MEDIUM_MODEL = Path.home() / ".cache" / "mace" / "MACE-OFF23_medium.model"
MACE_POLAR_MODEL = Path(
    os.environ.get(
        "MACE_POLAR_MODEL_PATH",
        "/dais/u/wedigs/graph_electrostatics/MACE-POLAR-1-M.model",
    )
)


def _gcc_major_version() -> int:
    """Major version of the ``gcc`` on PATH, 0 if there is none."""
    try:
        completed = subprocess.run(
            ["gcc", "-dumpversion"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return 0
    return int(completed.stdout.strip().split(".")[0])


@pytest.fixture(scope="session")
def inductor_compiler() -> None:
    if _gcc_major_version() < 10:
        pytest.skip(
            "torch inductor needs gcc >= 10 to compile for the CPU "
            "(on DAIS: module load gcc/15)"
        )


def mace_available() -> bool:
    return importlib.util.find_spec("mace") is not None


def export_script() -> ModuleType:
    """``scripts/export_mace_featurizer.py`` as a module (needs mace-torch to run)."""
    name = "export_mace_featurizer"
    if name not in sys.modules:
        specification = importlib.util.spec_from_file_location(
            name, REPOSITORY_ROOT / "scripts" / f"{name}.py"
        )
        assert specification is not None and specification.loader is not None
        module = importlib.util.module_from_spec(specification)
        sys.modules[name] = module
        specification.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture(scope="session")
def export_module() -> ModuleType:
    """The export script, for the reference tests: the full mace-torch model's
    features. Skips without mace-torch."""
    if not mace_available():
        pytest.skip("needs mace-torch (the mace group)")
    return export_script()


def _exported_featurizer(
    environment_variable: str,
    model_path: Path,
    directory_factory: pytest.TempPathFactory,
) -> Path:
    named = os.environ.get(environment_variable)
    if named:
        return Path(named)
    if not mace_available():
        pytest.skip(f"needs mace-torch (the mace group) or {environment_variable}")
    if not model_path.exists():
        pytest.skip(f"{model_path} is missing")
    directory = directory_factory.mktemp(model_path.stem) / "featurizer"
    export_script().export_featurizer(model_path, directory)
    return directory


@pytest.fixture(scope="session")
def mace_off_featurizer_directory(tmp_path_factory) -> Path:
    return _exported_featurizer(
        "MACE_OFF_FEATURIZER_PATH", MACE_OFF_MEDIUM_MODEL, tmp_path_factory
    )


@pytest.fixture(scope="session")
def mace_polar_featurizer_directory(tmp_path_factory) -> Path:
    if os.environ.get("RUN_POLAR_TESTS") != "1":
        pytest.skip("set RUN_POLAR_TESTS=1 (and MACE_POLAR_MODEL_PATH) for MACE-POLAR")
    return _exported_featurizer(
        "MACE_POLAR_FEATURIZER_PATH", MACE_POLAR_MODEL, tmp_path_factory
    )
