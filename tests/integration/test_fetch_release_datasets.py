"""Exercise the release CLI with real native bundles and an offline Hub stand-in."""

import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from remedi_data.dataset import Dataset
from remedi_data.format.table import sha256_of_file
from testing import load_script_module, write_small_dataset

downloader = load_script_module(
    Path(__file__).resolve().parents[2]
    / "scripts/dataset_creation/fetch_release_datasets.py"
)
FILES = ("dataset.yaml", "provenance.yaml", "table.parquet", "structures.atp")
DATASETS = {"qm9or", "chiralcat", "ir_luminescence", "tmc_polymerization"}


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace only the network boundary and the expected synthetic manifest hashes."""

    def download(
        repository: str,
        *,
        repo_type: str,
        revision: str,
        allow_patterns: list[str],
        local_dir: Path,
    ) -> None:
        name = repository.removeprefix("steffen-wedig/rem3di-").replace("-", "_")
        assert repository == f"steffen-wedig/rem3di-{name.replace('_', '-')}"
        assert repo_type == "dataset"
        assert revision == downloader.RELEASES[name].revision
        assert set(allow_patterns) == {
            "SHA256SUMS",
            *(f"remedi/{name}/{file}" for file in FILES),
        }
        for relative in allow_patterns:
            target = local_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_path / "hub" / name / relative, target)

    mock = Mock(side_effect=download)
    monkeypatch.setattr(downloader, "snapshot_download", mock)
    return mock


def prepare_snapshot(root: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    snapshot = root / "hub" / name
    dataset = write_small_dataset(
        snapshot / "remedi",
        dataset_id=name,
        labels=[],
        metrics=None,
        targets=None,
        smiles=["C", "CO"],
    )
    manifest = snapshot / "SHA256SUMS"
    manifest.write_text(
        "".join(
            f"{sha256_of_file(dataset / file)}  remedi/{name}/{file}\n"
            for file in FILES
        )
    )
    release = downloader.RELEASES[name]
    monkeypatch.setitem(
        downloader.RELEASES,
        name,
        release.model_copy(update={"manifest_sha256": sha256_of_file(manifest)}),
    )
    return snapshot


@pytest.mark.parametrize("names", [[], ["tmc_polymerization", "ir_luminescence"]])
def test_download_and_offline_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hub: Mock,
    capsys: pytest.CaptureFixture[str],
    names: list[str],
) -> None:
    expected = set(names) or DATASETS
    for name in expected:
        prepare_snapshot(tmp_path, name, monkeypatch)
    output = tmp_path / "benchmarks"
    arguments = ["--output", str(output)]
    if names:
        arguments.extend(["--datasets", *names])
    downloader.main(arguments)
    assert hub.call_count == len(expected)
    assert {path.name for path in output.iterdir()} == expected
    assert f"eval_root: {output.resolve()}" in capsys.readouterr().out
    for name in expected:
        assert len(Dataset.open(output / name)) == 2

    hub.side_effect = AssertionError("Unexpected network access")
    downloader.main(arguments)
    damaged = output / "ir_luminescence/table.parquet"
    damaged.write_bytes(b"changed")
    with pytest.raises(SystemExit) as failure:
        downloader.main(arguments)
    assert failure.value.code == 1
    assert "table.parquet" in capsys.readouterr().err
    assert damaged.read_bytes() == b"changed"


@pytest.mark.parametrize(
    "file", ["SHA256SUMS", *(f"remedi/qm9or/{name}" for name in FILES)]
)
def test_bad_download_never_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hub: Mock,
    file: str,
) -> None:
    snapshot = prepare_snapshot(tmp_path, "qm9or", monkeypatch)
    (snapshot / file).write_bytes(b"corrupt")
    output = tmp_path / "benchmarks"
    with pytest.raises(SystemExit) as failure:
        downloader.main(["--output", str(output), "--datasets", "qm9or"])
    assert failure.value.code == 1
    hub.assert_called_once()
    assert not list(output.iterdir())


def test_interrupted_download_cleans_up(tmp_path: Path, hub: Mock) -> None:
    hub.side_effect = OSError("interrupted")
    output = tmp_path / "benchmarks"
    with pytest.raises(SystemExit) as failure:
        downloader.main(["--output", str(output), "--datasets", "chiralcat"])
    assert failure.value.code == 1
    assert not list(output.iterdir())
