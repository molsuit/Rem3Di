"""The vulture check drops pydantic-field and enum-member definitions, and nothing else."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest

from testing import load_script_module

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = WORKSPACE_ROOT / "tools" / "vulture" / "run_vulture.py"

MODELS_SOURCE = """\
from enum import Enum
from pydantic import BaseModel


class Base(BaseModel):
    base_field: int


class Derived(Base):
    derived_field: str = "x"


class Colour(str, Enum):
    red = "red"


class Plain:
    plain_attribute = 1

    def method(self):
        local_variable = 2
        return local_variable


print(Derived, Colour, Plain.plain_attribute, Plain().method())
"""

DEAD_CODE_SOURCE = """\
class Holder:
    def __init__(self):
        self.unrelated_attribute = 1
        # Shares its name with a pydantic field: still reported.
        self.base_field = 2


def unused_function():
    return Holder()
"""


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    return load_script_module(RUNNER_PATH)


def write_workspace(directory: Path, sources: dict[str, str]) -> None:
    package = directory / "package"
    package.mkdir()
    for file_name, source in sources.items():
        (package / file_name).write_text(source)


def test_field_and_member_definitions_of_models_enums_and_subclasses_are_located(
    runner: ModuleType, tmp_path: Path
) -> None:
    source = tmp_path / "models.py"
    source.write_text(MODELS_SOURCE)
    modules = runner.parse_modules([source.resolve()])

    locations = runner.model_field_locations(modules)

    assert runner.model_classes(modules) == {"Base", "Derived", "Colour"}
    assert {(location.name, location.line) for location in locations} == {
        ("base_field", 6),
        ("derived_field", 10),
        ("red", 14),
    }


def test_model_fields_are_dropped_and_dead_code_is_reported(
    runner: ModuleType, tmp_path: Path
) -> None:
    write_workspace(
        tmp_path, {"models.py": MODELS_SOURCE, "dead_code.py": DEAD_CODE_SOURCE}
    )
    settings = runner.VultureSettings(paths=["package"], min_confidence=60)

    result = runner.find_dead_code(settings, root=tmp_path)

    assert sorted(item.name for item in result.findings) == [
        "base_field",
        "unrelated_attribute",
        "unused_function",
    ]
    reported_field = next(item for item in result.findings if item.name == "base_field")
    assert reported_field.typ == "attribute"
    assert Path(reported_field.filename).name == "dead_code.py"
    assert result.exit_code == runner.DEAD_CODE_EXIT_CODE


def test_unused_model_fields_alone_pass(runner: ModuleType, tmp_path: Path) -> None:
    write_workspace(tmp_path, {"models.py": MODELS_SOURCE})
    settings = runner.VultureSettings(paths=["package"], min_confidence=60)

    result = runner.find_dead_code(settings, root=tmp_path)

    assert result.findings == []
    assert result.exit_code == 0


def test_a_file_that_does_not_parse_fails_the_check(
    runner: ModuleType, tmp_path: Path
) -> None:
    write_workspace(tmp_path, {"broken.py": "def broken(:\n"})
    settings = runner.VultureSettings(paths=["package"])

    result = runner.find_dead_code(settings, root=tmp_path)

    assert result.exit_code == runner.INPUT_ERROR_EXIT_CODE


def test_settings_load_from_pyproject(runner: ModuleType, tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[tool.vulture]\npaths = ["package"]\nmin_confidence = 80\n'
        'ignore-decorators = ["@property"]\n'
    )

    settings = runner.load_settings(pyproject)

    assert settings.paths == ["package"]
    assert settings.min_confidence == 80
    assert settings.ignore_decorators == ["@property"]


def test_settings_reject_a_missing_table_and_unknown_options(
    runner: ModuleType, tmp_path: Path
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[tool.other]\nvalue = 1\n")
    with pytest.raises(ValueError, match=r"no \[tool.vulture\] table"):
        runner.load_settings(pyproject)

    pyproject.write_text('[tool.vulture]\npaths = ["package"]\nunknown_option = 1\n')
    with pytest.raises(ValueError, match="unknown_option"):
        runner.load_settings(pyproject)


def test_workspace_settings_scan_existing_paths_including_the_reviewed_whitelist(
    runner: ModuleType,
) -> None:
    settings = runner.load_settings()

    assert "tools/vulture/whitelist_reviewed.py" in settings.paths
    assert all((WORKSPACE_ROOT / path).exists() for path in settings.paths)
