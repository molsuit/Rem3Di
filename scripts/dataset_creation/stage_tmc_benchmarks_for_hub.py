"""Stage the two transition-metal complex benchmarks as one Hugging Face dataset folder.

Collects, per benchmark, the label table and the cross-validation splits in long form
(both from the Rem3Di benchmark dataset), the benchmark structure of every complex (the lowest-energy intact conformer,
extended XYZ from the datasets repository) and the excluded complexes with reasons.
Every file is checked against the label table before it is copied; nothing is uploaded.
The Rem3Di dataset directories are added unchanged under ``remedi/``, which the
evaluation framework reads as an ``eval_root``. To download the released
benchmarks instead, use ``fetch_release_datasets.py``.

    uv run --no-sync python scripts/dataset_creation/stage_tmc_benchmarks_for_hub.py \
        --output /dais/fs/scratch/$USER/remedi/hub_staging/tmc-property-benchmarks
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REMEDI_DATASETS = Path(__file__).parents[2] / "benchmark_data" / "datasets"
SOURCE_REPOSITORY = Path("/dais/u/wedigs/tmc_polymerization_dataset/datasets")
SPLIT_PREFIX = "split__"
#: Directory of the published folder that is an ``eval_root`` of the framework.
REMEDI_DIRECTORY = "remedi"
REMEDI_DATASET_FILES = (
    "dataset.yaml",
    "table.parquet",
    "structures.atp",
    "provenance.yaml",
)
CARD = Path(__file__).with_name("tmc_benchmarks_dataset_card.md")


@dataclass(frozen=True)
class Benchmark:
    """Where the files of one benchmark come from."""

    dataset_id: str
    source_directory: str
    complex_count: int

    @property
    def source(self) -> Path:
        return SOURCE_REPOSITORY / self.source_directory / "outputs"


BENCHMARKS = (
    Benchmark("tmc_polymerization", "polymerization", 849),
    Benchmark("ir_luminescence", "ir_luminescence", 1259),
)


def frame_complex_ids(path: Path) -> list[int]:
    """The complex id of every frame of an extended XYZ file, in file order.

    Raises:
        ValueError: if a comment line carries no ``complex_id``.
    """
    complex_ids = []
    with path.open() as lines:
        while count_line := lines.readline():
            comment = lines.readline()
            fields = dict(
                field.split("=", 1) for field in comment.split() if "=" in field
            )
            if "complex_id" not in fields:
                raise ValueError(f"{path}: frame without complex_id")
            complex_ids.append(int(fields["complex_id"]))
            for _ in range(int(count_line)):
                lines.readline()
    return complex_ids


def excluded_complexes(benchmark: Benchmark, kept: set[int]) -> pd.DataFrame:
    """Every complex of the source that is not in the benchmark, with the reason."""
    if benchmark.dataset_id == "ir_luminescence":
        return pd.read_csv(benchmark.source / "benchmarks" / "dropped.csv")
    database = benchmark.source / "polymerization.db"
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        complexes = pd.read_sql(
            "SELECT complex_id, scheme_id, category, metal, status, exclusion_reason "
            "FROM complexes ORDER BY complex_id",
            connection,
        )
    excluded = complexes[~complexes.complex_id.isin(kept)].copy()
    built = excluded.status == "built"
    excluded.loc[built, "exclusion_reason"] = "no structure from the template pipeline"
    if excluded.exclusion_reason.isna().any():
        raise ValueError("an excluded polymerization complex has no reason")
    return excluded.drop(columns="status").rename(
        columns={"exclusion_reason": "reason"}
    )


def long_splits(table: pd.DataFrame, split_columns: list[str]) -> pd.DataFrame:
    """The split columns as one row per (complex, split family, repeat, fold) with the
    role of the complex in that fold (train, valid or test).

    Raises:
        ValueError: if a column name is not ``split__<family>__r<repeat>f<fold>``, or a
            complex is not in exactly one test fold of every repeat.
    """
    long = table.melt(
        id_vars="complex_id",
        value_vars=split_columns,
        var_name="split_column",
        value_name="role",
    )
    parts = long.split_column.str.extract(SPLIT_PREFIX + r"(.+)__r(\d+)f(\d+)$")
    if parts.isna().any().any():
        raise ValueError("a split column does not follow the naming scheme")
    long["split_family"] = parts[0]
    long["repeat"] = parts[1].astype(int)
    long["fold"] = parts[2].astype(int)
    tests = (
        long[long.role == "test"]
        .groupby(["complex_id", "split_family", "repeat"])
        .size()
    )
    repeats = long.groupby(["complex_id", "split_family", "repeat"]).ngroups
    if len(tests) != repeats or (tests != 1).any():
        raise ValueError("a complex is not in exactly one test fold of a repeat")
    return long[["complex_id", "split_family", "repeat", "fold", "role"]]


def stage_remedi_dataset(benchmark: Benchmark, output: Path) -> list[Path]:
    """Copy the Rem3Di benchmark directory unchanged to ``remedi/<dataset id>``, so
    that the evaluation framework reads the published files as they are.

    Raises:
        FileNotFoundError: if a file of the dataset directory is missing.
    """
    target = output / REMEDI_DIRECTORY / benchmark.dataset_id
    target.mkdir(parents=True, exist_ok=True)
    files = []
    for name in REMEDI_DATASET_FILES:
        shutil.copyfile(REMEDI_DATASETS / benchmark.dataset_id / name, target / name)
        files.append(target / name)
    return files


def stage(benchmark: Benchmark, output: Path) -> list[Path]:
    """Copy the files of one benchmark into ``output`` and return them.

    Raises:
        ValueError: if a file does not describe the complexes of the label table.
    """
    target = output / benchmark.dataset_id
    target.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(REMEDI_DATASETS / benchmark.dataset_id / "table.parquet")
    complex_ids = table.complex_id.astype(int).tolist()
    if len(table) != benchmark.complex_count or len(set(complex_ids)) != len(table):
        raise ValueError(f"{benchmark.dataset_id}: unexpected label table")
    kept = set(complex_ids)

    structures = benchmark.source / "benchmarks" / "rank0.extxyz"
    if sorted(frame_complex_ids(structures)) != sorted(complex_ids):
        raise ValueError(f"{structures} does not hold one frame per complex")

    split_columns = [name for name in table.columns if name.startswith(SPLIT_PREFIX)]
    files = [target / "table.parquet", target / "splits.parquet"]
    table.drop(columns=split_columns).to_parquet(files[0], index=False)
    long_splits(table, split_columns).to_parquet(files[1], index=False)
    shutil.copyfile(structures, target / "structures.extxyz")
    files.append(target / "structures.extxyz")
    excluded = excluded_complexes(benchmark, kept)
    if kept & set(excluded.complex_id):
        raise ValueError(f"{benchmark.dataset_id}: an excluded complex is kept")
    excluded.to_csv(target / "excluded.csv", index=False)
    files.append(target / "excluded.csv")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    files = [arguments.output / "README.md"]
    shutil.copyfile(CARD, files[0])
    for benchmark in BENCHMARKS:
        files += stage(benchmark, arguments.output)
        files += stage_remedi_dataset(benchmark, arguments.output)
    checksums = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  "
        f"{path.relative_to(arguments.output)}"
        for path in files
    ]
    (arguments.output / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    for path in files:
        megabytes = path.stat().st_size / 1e6
        print(f"{megabytes:8.1f} MB  {path.relative_to(arguments.output)}")


if __name__ == "__main__":
    main()
