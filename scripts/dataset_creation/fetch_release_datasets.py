"""Fetch the native REM3DI benchmarks from the four pinned Hub revisions.

    uv run --package remedi-data python scripts/dataset_creation/fetch_release_datasets.py --output benchmarks

Use the printed eval_root in evaluation and fine-tuning configurations.
A verified existing dataset is reused offline. Choose a new output directory
to keep prior benchmark revisions intact.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field

from remedi_data.dataset import Dataset
from remedi_data.format.table import read_bundle, sha256_of_file


class BenchmarkRelease(BaseModel, frozen=True):
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


RELEASES = {
    "chiralcat": BenchmarkRelease(
        revision="2387b72c7fa92b5f5f2075b419637a3eb8965f4a",
        manifest_sha256="e9e39238799efc34ad6fc47433176f402a1be9e7f70167797400fe5f82f5dd50",
    ),
    "tmc_polymerization": BenchmarkRelease(
        revision="d1962d8ea481d8c1ff14ce82a4de2f6c8550c8a2",
        manifest_sha256="e54b3429cd175e39c9fcf6353a06deb4d7fd0fa39b931afa9383e46c4f652002",
    ),
    "ir_luminescence": BenchmarkRelease(
        revision="e117e0ac099ef860e58883582b2e6422cd3b2126",
        manifest_sha256="1f2c86d64fa77a901fa3eb25b80f8237172f66adba4ae8cf305f63a9ff606422",
    ),
    "qm9or": BenchmarkRelease(
        revision="4ee3c2b59dd1649fad16072c7f89c14379965156",
        manifest_sha256="3c7def4803e9a2083f313f52f30e94ebb23f505792e9e3686503ce5424c0decc",
    ),
}
FILES = ("dataset.yaml", "provenance.yaml", "table.parquet", "structures.atp")


def verify(path: Path, release: BenchmarkRelease) -> int:
    manifest = path / "SHA256SUMS"
    if sha256_of_file(manifest) != release.manifest_sha256:
        raise ValueError(f"{path}: unexpected benchmark release")
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in manifest.read_text().splitlines()
        )
    }
    for name in FILES:
        if sha256_of_file(path / name) != hashes.get(f"remedi/{path.name}/{name}"):
            raise ValueError(f"{path}: unexpected file {name}")
    bundle = read_bundle(path)
    dataset = Dataset.open(path)
    outputs = bundle.provenance.outputs
    if outputs is None or outputs.structures_sha256 != dataset.structures_sha256():
        raise ValueError(f"{path}: geometry or charge mismatch")
    return len(dataset)


def fetch(output: Path, name: str) -> int:
    release = RELEASES[name]
    target = output / name
    if target.exists():
        return verify(target, release)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        root = Path(temporary)
        snapshot_download(
            f"steffen-wedig/rem3di-{name.replace('_', '-')}",
            repo_type="dataset",
            revision=release.revision,
            allow_patterns=["SHA256SUMS", *[f"remedi/{name}/{file}" for file in FILES]],
            local_dir=root,
        )
        staged = root / "remedi" / name
        (root / "SHA256SUMS").rename(staged / "SHA256SUMS")
        count = verify(staged, release)
        staged.rename(target)
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download and verify the native REM3DI benchmark datasets.",
        epilog="Existing datasets are verified offline. Use a fresh directory to replace a different release.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory to use as eval_root."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(RELEASES),
        default=list(RELEASES),
        help="Select one or more benchmarks (default: all four).",
    )
    arguments = parser.parse_args(argv)
    for name in dict.fromkeys(arguments.datasets):
        try:
            count = fetch(arguments.output, name)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Could not prepare {name}: {error}\n")
        print(f"{name}: verified {count:,} structures")
    print(f"eval_root: {arguments.output.resolve()}")


if __name__ == "__main__":
    main()
