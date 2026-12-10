"""The three table files of a bundle or dataset (``remedi_data.format.table``,
``BENCHMARK_DATA_FORMAT.md`` §4.1).

Covers the disk round trip, the checks ``read_bundle`` runs on every open, the
single-file readers, the atomic write, the content hash, the data identity a
descriptor cache keys on, and discovery.

The bundle package is torch-free, so this module also runs without the
workspace conftest::

    uv run --no-sync pytest --noconftest packages/remedi-data/tests/format/test_table.py -q
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
import yaml

from remedi_data.format import (
    PROVENANCE_FILENAME,
    SPEC_FILENAME,
    STRUCTURES_FILENAME,
    TABLE_FILENAME,
    Bundle,
    BundleValidationError,
    EvalMetric,
    LabelColumn,
    TaskType,
    content_hash_of_table,
    discover_bundles,
    discover_datasets,
    is_dataset_directory,
    normalize_table,
    read_bundle,
    read_provenance,
    read_table,
    read_table_polars,
    sha256_of_file,
    structures_identity,
    table_columns,
    write_bundle,
    write_table_files,
)
from remedi_data.format import table as table_module
from testing import (
    GEOMETRY_LIMITS,
    make_bundle,
    make_dataset_spec,
    make_dataset_table,
    make_provenance,
    write_smiles_bundle,
)

THREE_FILES = sorted([SPEC_FILENAME, TABLE_FILENAME, PROVENANCE_FILENAME])


def has_problem(problems: list[str], pattern: str) -> bool:
    """Whether some problem matches ``pattern`` from its start (the invariant number)."""
    return any(re.match(pattern, problem) for problem in problems)


def set_value(row: int, column: str, value: object) -> Callable[[pd.DataFrame], None]:
    def mutate(table: pd.DataFrame) -> None:
        table.loc[row, column] = value

    return mutate


# --------------------------------------------------------------- round trips


def test_a_bundle_round_trips_through_disk(tmp_path: Path) -> None:
    bundle = make_bundle()
    directory = tmp_path / "synthetic6"
    written = write_bundle(bundle, directory)

    # exactly the three files: no staging files are left behind
    assert sorted(path.name for path in directory.iterdir()) == THREE_FILES
    # the caller's provenance is not mutated by the writer
    assert bundle.provenance.outputs is None
    assert bundle.provenance.prepared_at is None

    reloaded = read_bundle(directory)
    pd.testing.assert_frame_equal(
        reloaded.table, normalize_table(bundle.table, bundle.spec)
    )
    assert reloaded.spec == bundle.spec
    assert reloaded.provenance == written
    assert str(reloaded.table["enantiomer_of"].dtype) == "Int64"

    counts = reloaded.provenance.counts
    assert counts.final_rows == 6
    assert counts.per_split == {"train": 3, "valid": 1, "test": 1, "unassigned": 1}
    assert counts.per_label_non_null == {"activity": 4, "logp": 5}
    assert counts.stereoisomer_straddling_constitutions == 0
    # the preparer's own counts are kept
    assert counts.source_molecules == 6
    assert counts.dropped == {"element_gate": 2}
    outputs = reloaded.provenance.outputs
    assert outputs is not None
    assert outputs.table_parquet.rows == 6
    assert outputs.table_parquet.content_sha256 == content_hash_of_table(reloaded.table)
    assert outputs.structures_sha256 is None
    assert reloaded.provenance.prepared_at is not None
    assert reloaded.provenance.geometry_limits == GEOMETRY_LIMITS
    # the data identity of a bundle is its table's content hash, which a read
    # bundle hands out without hashing again
    assert structures_identity(directory) == outputs.table_parquet.content_sha256
    assert reloaded.content_sha256 == outputs.table_parquet.content_sha256


@pytest.mark.parametrize(
    "variant",
    [{"smiles": False}, {"evaluation": False}, {"require_enantiomer_pairs": True}],
    ids=["without-smiles", "corpus", "required-pairs"],
)
def test_every_bundle_variant_round_trips(tmp_path: Path, variant: dict) -> None:
    bundle = make_bundle(**variant)
    write_bundle(bundle, tmp_path / "synthetic6")
    reloaded = read_bundle(tmp_path / "synthetic6")
    pd.testing.assert_frame_equal(
        reloaded.table, normalize_table(bundle.table, bundle.spec)
    )
    assert reloaded.spec == bundle.spec
    counts = reloaded.provenance.counts
    if bundle.spec.evaluation is None:  # a corpus counts no splits
        assert counts.per_split == {}
    else:
        assert sum(counts.per_split.values()) == 6


def test_write_bundle_normalizes_dtypes(tmp_path: Path) -> None:
    """int32 ids and a plain-object split column are coerced before writing, so
    the bundle reads back, and hashes, like one written with the format dtypes."""
    bundle = make_bundle()
    bundle.table["stereoisomer_id"] = bundle.table["stereoisomer_id"].astype("int32")
    bundle.table["split"] = bundle.table["split"].astype(object)
    coerced = write_bundle(bundle, tmp_path / "coerced").outputs
    reference = write_bundle(make_bundle(), tmp_path / "reference").outputs
    assert coerced is not None and reference is not None
    assert coerced.table_parquet.content_sha256 == (
        reference.table_parquet.content_sha256
    )
    pd.testing.assert_frame_equal(
        read_bundle(tmp_path / "coerced").table,
        read_bundle(tmp_path / "reference").table,
    )


def _give_the_spec_structures(bundle: Bundle) -> None:
    bundle.spec = bundle.spec.with_structures("etkdg_mmff")


def _leak_the_alanine_pair(bundle: Bundle) -> None:
    bundle.table["split"] = ["train", "valid", "test", "train", "test", "train"]


@pytest.mark.parametrize(
    "mutation, pattern",
    [(_give_the_spec_structures, ".*geometry_origin"), (_leak_the_alanine_pair, "6:")],
    ids=["dataset-spec", "leaking-split"],
)
def test_write_bundle_refuses_and_writes_nothing(
    tmp_path: Path, mutation: Callable[[Bundle], None], pattern: str
) -> None:
    bundle = make_bundle()
    mutation(bundle)
    with pytest.raises(BundleValidationError) as raised:
        write_bundle(bundle, tmp_path / "broken")
    assert has_problem(raised.value.problems, pattern), raised.value.problems
    assert raised.value.directory == tmp_path / "broken"
    assert not (tmp_path / "broken").exists()


def test_write_bundle_refuses_a_provenance_of_another_dataset(tmp_path: Path) -> None:
    bundle = make_bundle()
    bundle.provenance = make_provenance("another_dataset")
    with pytest.raises(BundleValidationError, match=r"provenance\.dataset_id"):
        write_bundle(bundle, tmp_path / "synthetic6")
    assert not list((tmp_path / "synthetic6").glob("*"))


def test_an_unwritten_bundle_has_no_recorded_content_hash() -> None:
    with pytest.raises(BundleValidationError, match="records no outputs"):
        _ = make_bundle().content_sha256


def _set_recorded_output(key: str, value: object) -> Callable[[dict], dict]:
    def edit(document: dict) -> dict:
        document["outputs"]["table.parquet"][key] = value
        return document

    return edit


def _without_outputs(document: dict) -> dict:
    return {key: value for key, value in document.items() if key != "outputs"}


TAMPERINGS: dict[str, tuple[str, Callable, str]] = {
    "tampered-hash": (
        PROVENANCE_FILENAME,
        _set_recorded_output("content_sha256", "0" * 64),
        ".*content_sha256",
    ),
    "wrong-row-count": (
        PROVENANCE_FILENAME,
        _set_recorded_output("rows", 7),
        ".*7 rows",
    ),
    "no-outputs": (PROVENANCE_FILENAME, _without_outputs, ".*no outputs"),
    "spec-not-a-mapping": (SPEC_FILENAME, lambda _: ["a", "list"], ".*not a mapping"),
    "format-version": (
        SPEC_FILENAME,
        lambda document: {**document, "format_version": 2},
        "format_version 2 is not supported",
    ),
    # a changed label value moves the content hash away from the record
    "tampered-table": (TABLE_FILENAME, set_value(0, "logp", 42.0), ".*content_sha256"),
    "invariant-on-disk": (TABLE_FILENAME, set_value(5, "split", "TEST"), "5:"),
}


@pytest.mark.parametrize(
    "filename, edit, pattern", TAMPERINGS.values(), ids=TAMPERINGS.keys()
)
def test_read_bundle_rejects_a_tampered_directory(
    tmp_path: Path, filename: str, edit: Callable, pattern: str
) -> None:
    path = write_smiles_bundle(tmp_path) / filename
    if filename == TABLE_FILENAME:
        table = pd.read_parquet(path)
        edit(table)
        table.to_parquet(path, index=False)
    else:
        path.write_text(yaml.safe_dump(edit(yaml.safe_load(path.read_text()))))
    with pytest.raises(BundleValidationError) as raised:
        read_bundle(path.parent)
    assert has_problem(raised.value.problems, pattern), raised.value.problems


@pytest.mark.parametrize("missing", THREE_FILES)
def test_read_bundle_reports_a_missing_file(tmp_path: Path, missing: str) -> None:
    directory = write_smiles_bundle(tmp_path)
    (directory / missing).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        read_bundle(directory)


def test_single_file_readers_do_not_validate(tmp_path: Path) -> None:
    """A table ``read_bundle`` refuses still reads alone, whole or by column."""
    directory = write_smiles_bundle(tmp_path)
    table = pd.read_parquet(directory / TABLE_FILENAME)
    table.loc[5, "split"] = "TEST"
    table.to_parquet(directory / TABLE_FILENAME, index=False)
    with pytest.raises(BundleValidationError):
        read_bundle(directory)

    assert read_table(directory)["split"].tolist()[5] == "TEST"
    subset = read_table(directory, columns=["stereoisomer_id", "split"])
    assert list(subset.columns) == ["stereoisomer_id", "split"]
    assert len(subset) == 6
    assert read_provenance(directory).dataset_id == "synthetic6"


def test_the_polars_reader_and_the_schema_match_the_pandas_reader(
    tmp_path: Path,
) -> None:
    directory = write_smiles_bundle(tmp_path)
    assert table_columns(directory) == list(read_table(directory).columns)
    columns = ["stereoisomer_id", "split"]
    pd.testing.assert_frame_equal(
        read_table_polars(directory, columns=columns).to_pandas(),
        read_table(directory, columns=columns),
        check_dtype=False,
    )
    (directory / TABLE_FILENAME).unlink()
    for reader in (read_table, read_table_polars, table_columns):
        with pytest.raises(FileNotFoundError, match=TABLE_FILENAME):
            reader(directory)


# ------------------------------------------------------------ atomic writes


def test_a_failed_write_leaves_no_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table is staged, then the provenance dump fails: nothing lands."""

    def failing_write(path: Path, model, **options) -> None:
        if path.name.startswith(f".{PROVENANCE_FILENAME}"):
            raise OSError("disk full")
        path.write_text("staged")

    monkeypatch.setattr(table_module, "write_model", failing_write)
    with pytest.raises(OSError, match="disk full"):
        write_bundle(make_bundle(), tmp_path / "synthetic6")
    assert list((tmp_path / "synthetic6").iterdir()) == []


def test_a_failed_rewrite_keeps_the_previous_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = write_smiles_bundle(tmp_path)
    before = {path.name: path.read_bytes() for path in directory.iterdir()}

    def failing_parquet_write(*args, **kwargs) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(table_module, "write_parquet_table", failing_parquet_write)
    with pytest.raises(OSError):
        write_bundle(make_bundle(), directory)
    monkeypatch.undo()

    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before
    read_bundle(directory)


def test_a_dataset_records_its_structures_hash_as_its_identity(tmp_path: Path) -> None:
    spec = make_dataset_spec(
        dataset_id="small",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[EvalMetric.mae],
    )
    table = make_dataset_table(
        spec, ["CCO", "CCN"], np.array([0.0, 1.0]), {"split": ["train", "test"]}
    )
    written = write_table_files(
        tmp_path,
        spec,
        normalize_table(table, spec),
        make_provenance("small"),
        structures_sha256="a" * 64,
    )
    assert written.outputs is not None
    assert written.outputs.structures_sha256 == "a" * 64
    assert sorted(path.name for path in tmp_path.iterdir()) == THREE_FILES
    assert read_provenance(tmp_path) == written
    assert structures_identity(tmp_path) == "a" * 64


def test_structures_identity_needs_a_provenance_with_outputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        structures_identity(tmp_path)
    (tmp_path / PROVENANCE_FILENAME).write_text(
        yaml.safe_dump(make_provenance("x").model_dump(mode="json", exclude_none=True))
    )
    with pytest.raises(BundleValidationError, match="no outputs"):
        structures_identity(tmp_path)


# ------------------------------------------------------------------ hashing


def test_the_content_hash_does_not_move_with_the_parquet_writer_settings(
    tmp_path: Path,
) -> None:
    table = make_bundle().table
    writer_settings: list[tuple[Literal["snappy", "zstd"], int | None]] = [
        ("snappy", None),
        ("zstd", None),
        ("snappy", 2),
    ]
    paths = [tmp_path / f"{index}.parquet" for index in range(len(writer_settings))]
    for path, (compression, row_group_size) in zip(paths, writer_settings, strict=True):
        table.to_parquet(
            path, index=False, compression=compression, row_group_size=row_group_size
        )
    # precondition: the three files differ byte for byte
    assert len({hashlib.sha256(path.read_bytes()).digest() for path in paths}) == 3
    reread = [pd.read_parquet(path) for path in paths]
    assert len({content_hash_of_table(frame) for frame in reread}) == 1


@pytest.mark.parametrize(
    "mutation, moves",
    [
        pytest.param(
            lambda table: table.replace({"logp": {-3.0: -2.9}}), True, id="value"
        ),
        pytest.param(
            lambda table: table.rename(columns={"logp": "log_p"}),
            True,
            id="column-name",
        ),
        pytest.param(
            lambda table: table.astype({"molecule_id": "int32"}),
            True,
            id="integer-width",
        ),
        # the string backend is not content
        pytest.param(
            lambda table: table.astype({"isomeric_smiles": "object"}),
            False,
            id="smiles-backend",
        ),
        pytest.param(
            lambda table: table.astype({"split": "object"}), False, id="split-backend"
        ),
    ],
)
def test_content_hash_reacts_to_values_names_and_dtypes(
    mutation: Callable[[pd.DataFrame], pd.DataFrame], moves: bool
) -> None:
    table = make_bundle().table
    changed = mutation(table.copy())
    assert (content_hash_of_table(changed) != content_hash_of_table(table)) is moves


def test_sha256_of_file_streams_the_bytes(tmp_path: Path) -> None:
    path = tmp_path / "bytes.bin"
    path.write_bytes(bytes(range(256)) * 5000)
    assert sha256_of_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_pinning_table(value: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "structure_id": np.arange(3, dtype=np.int64),
            "enantiomer_of": pd.array([1, 0, None], dtype="Int64"),
            "value": value,
            "name": pd.array(["a", None, "c"], dtype="str"),
        }
    )


def test_content_hash_folds_negative_zero_and_is_pinned() -> None:
    """pandas 3.0 and 3.1 hash ``-0.0`` differently, which moved tmQM's recorded
    hash; the hash folds it into ``0.0``. The pinned digest was computed with
    pandas 3.0.6 and 3.1.1 alike, so a pandas upgrade that moves it fails here
    instead of in every ``read_bundle``."""
    with_negative_zero = _hash_pinning_table([0.0, -0.0, 1.5])
    with_zero = _hash_pinning_table([0.0, 0.0, 1.5])
    assert content_hash_of_table(with_negative_zero) == content_hash_of_table(with_zero)
    assert (
        content_hash_of_table(with_negative_zero)
        == "133d4712d15256dbfcf872537b52b878219476d6845d81bbf3b2e562101434ec"
    )


# ---------------------------------------------------------------- discovery


def test_discovery_tells_bundles_from_datasets(tmp_path: Path) -> None:
    """A dataset is a bundle directory plus a ``structures.atp``."""
    write_smiles_bundle(tmp_path, dataset_id="zeta")
    write_smiles_bundle(tmp_path / "tdc", dataset_id="AMES")
    write_smiles_bundle(tmp_path, dataset_id="alpha")
    for root, dataset_id in [("", "omega"), ("", "beta"), ("nested", "too_deep")]:
        directory = write_smiles_bundle(tmp_path / root, dataset_id=dataset_id)
        (directory / STRUCTURES_FILENAME).write_bytes(b"")
    (tmp_path / "structures_only").mkdir()
    (tmp_path / "structures_only" / STRUCTURES_FILENAME).write_bytes(b"")
    (tmp_path / "status.yaml").write_text("n_tasks: 0\n")

    # bundles are found at any depth; datasets only directly under the root
    assert discover_bundles(tmp_path) == [
        tmp_path / "alpha",
        tmp_path / "tdc" / "AMES",
        tmp_path / "zeta",
    ]
    discovered = discover_datasets(tmp_path)
    assert [path.name for path, _ in discovered] == ["beta", "omega"]
    assert [spec.dataset_id for _, spec in discovered] == ["beta", "omega"]
    assert is_dataset_directory(tmp_path / "beta")
    assert not is_dataset_directory(tmp_path / "zeta")
    assert not is_dataset_directory(tmp_path / "structures_only")
    assert discover_bundles(tmp_path / "missing") == []
    assert discover_datasets(tmp_path / "missing") == []


def test_discover_datasets_raises_on_an_unreadable_spec(tmp_path: Path) -> None:
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / SPEC_FILENAME).write_text("format_version: 99\n")
    (directory / STRUCTURES_FILENAME).write_bytes(b"")
    with pytest.raises(BundleValidationError, match="format_version"):
        discover_datasets(tmp_path)
