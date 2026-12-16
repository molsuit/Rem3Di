"""Pre-commit and CI entry point: run vulture, minus pydantic fields and enum members.

Vulture cannot see that a pydantic field or an enum member is read through yaml
or serialization, so it reports every one that no code reads by name as an
unused variable. Whitelisting their bare names (``_.name``) would also mark
every same-named attribute or variable anywhere in the workspace as used, which
hides real dead code. Instead this drops exactly the findings whose location
(file, line, name) is a field or member definition of a pydantic model or enum
class, and reports everything else.

Settings come from ``[tool.vulture]`` in the workspace ``pyproject.toml``; the
names kept on purpose are in ``whitelist_reviewed.py``, which is one of the
scanned paths. Exit code 0 means no findings, 3 (vulture's own code) means dead
code was found, 1 means a file could not be read or parsed.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError
from vulture.core import Item, Vulture

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = WORKSPACE_ROOT / "pyproject.toml"
DEAD_CODE_EXIT_CODE = 3
INPUT_ERROR_EXIT_CODE = 1
# Classes whose class-level assignments are fields or members, and everything
# deriving from them (directly or through other workspace classes, matched by name).
ROOT_MODEL_BASES = frozenset(
    {"BaseModel", "RootModel", "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
)
SKIPPED_DIRECTORIES = frozenset({".venv", "__pycache__"})


class VultureSettings(BaseModel):
    """The ``[tool.vulture]`` table of ``pyproject.toml`` (the options this runner supports)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paths: list[str]
    exclude: list[str] = []
    ignore_names: list[str] = []
    ignore_decorators: list[str] = []
    min_confidence: int = 0
    sort_by_size: bool = False


@dataclass(frozen=True)
class DefinitionLocation:
    """Where a name is bound at class level: resolved file, line and name."""

    path: Path
    line: int
    name: str


@dataclass(frozen=True)
class ParsedModule:
    path: Path
    tree: ast.Module


def load_settings(pyproject_path: Path = PYPROJECT_PATH) -> VultureSettings:
    with pyproject_path.open("rb") as handle:
        pyproject = tomllib.load(handle)
    table = pyproject.get("tool", {}).get("vulture")
    if table is None:
        raise ValueError(f"{pyproject_path} has no [tool.vulture] table")
    return VultureSettings.model_validate(
        {key.replace("-", "_"): value for key, value in table.items()}
    )


def python_files(paths: Iterable[Path]) -> list[Path]:
    """Every ``.py`` file at or below ``paths``, outside virtual environments and caches."""
    files: set[Path] = set()
    for path in paths:
        if path.is_file():
            files.add(path.resolve())
        elif path.is_dir():
            files.update(
                candidate.resolve()
                for candidate in path.rglob("*.py")
                if not SKIPPED_DIRECTORIES.intersection(candidate.parts)
            )
        else:
            raise FileNotFoundError(f"vulture path {path} does not exist")
    return sorted(files)


def parse_modules(files: Iterable[Path]) -> list[ParsedModule]:
    """Parse ``files``; one that does not parse is skipped here (vulture reports it)."""
    modules: list[ParsedModule] = []
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError):
            continue
        modules.append(ParsedModule(path=path, tree=tree))
    return modules


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):  # Generic[...] / RootModel[...]
        return _base_name(node.value)
    return None


def _class_level_targets(class_node: ast.ClassDef) -> Iterable[ast.Name]:
    for statement in class_node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            yield statement.target
        elif isinstance(statement, ast.Assign):
            yield from (
                target for target in statement.targets if isinstance(target, ast.Name)
            )


def model_classes(modules: Iterable[ParsedModule]) -> set[str]:
    """Names of every class deriving from a pydantic model or enum base."""
    bases_by_class: dict[str, set[str]] = {}
    for module in modules:
        for node in ast.walk(module.tree):
            if isinstance(node, ast.ClassDef):
                bases = {name for base in node.bases if (name := _base_name(base))}
                bases_by_class.setdefault(node.name, set()).update(bases)

    found: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, bases in bases_by_class.items():
            if name not in found and bases & (ROOT_MODEL_BASES | found):
                found.add(name)
                changed = True
    return found


def model_field_locations(modules: list[ParsedModule]) -> set[DefinitionLocation]:
    """Definition sites of the fields and members of every pydantic model and enum."""
    classes = model_classes(modules)
    return {
        DefinitionLocation(path=module.path, line=target.lineno, name=target.id)
        for module in modules
        for node in ast.walk(module.tree)
        if isinstance(node, ast.ClassDef) and node.name in classes
        for target in _class_level_targets(node)
    }


def is_model_field(item: Item, field_locations: set[DefinitionLocation]) -> bool:
    location = DefinitionLocation(
        path=Path(item.filename).resolve(), line=item.first_lineno, name=item.name
    )
    return item.typ == "variable" and location in field_locations


@dataclass(frozen=True)
class VultureResult:
    findings: list[Item]
    exit_code: int


def find_dead_code(
    settings: VultureSettings, root: Path = WORKSPACE_ROOT
) -> VultureResult:
    """Run vulture over ``settings.paths`` (relative to ``root``) and drop model fields."""
    paths = [root / path for path in settings.paths]
    vulture = Vulture(
        ignore_names=settings.ignore_names,
        ignore_decorators=settings.ignore_decorators,
    )
    vulture.scavenge(paths, exclude=settings.exclude)
    field_locations = model_field_locations(parse_modules(python_files(paths)))
    findings = [
        item
        for item in vulture.get_unused_code(
            min_confidence=settings.min_confidence,
            sort_by_size=settings.sort_by_size,
        )
        if not is_model_field(item, field_locations)
    ]
    if vulture.exit_code:  # a file vulture could not read or parse
        exit_code = INPUT_ERROR_EXIT_CODE
    elif findings:
        exit_code = DEAD_CODE_EXIT_CODE
    else:
        exit_code = 0
    return VultureResult(findings=findings, exit_code=exit_code)


def main() -> int:
    try:
        settings = load_settings()
    except (OSError, tomllib.TOMLDecodeError, ValueError, ValidationError) as error:
        print(f"cannot read the vulture settings: {error}", file=sys.stderr)
        return INPUT_ERROR_EXIT_CODE
    try:
        result = find_dead_code(settings)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return INPUT_ERROR_EXIT_CODE
    for item in result.findings:
        report = item.get_report(add_size=settings.sort_by_size)
        print(report.replace(f"{WORKSPACE_ROOT}/", ""))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
