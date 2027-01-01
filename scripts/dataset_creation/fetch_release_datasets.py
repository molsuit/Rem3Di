"""Fetch the native REM3DI benchmarks from the four pinned Hub revisions.

    uv run --package remedi-data --no-default-groups python scripts/dataset_creation/fetch_release_datasets.py --output benchmarks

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
        revision="f35502d266634f4f1107bf3787622d2c66cf8568",
        manifest_sha256="b0a2c9d113a278c82e79f3339ac6935e68b8ad06812e559a940a8d6d046f9a76",
    ),
    "tmc_polymerization": BenchmarkRelease(
        revision="b214c57c8295c9b5dd180b3f4c9648f840c565b4",
        manifest_sha256="c666d20aeca1c6819d14c2ec776f267345843a8437223ae8cefdf4b9395b3ffb",
    ),
    "ir_luminescence": BenchmarkRelease(
        revision="61e1127193e6fadc34d7ba3fe460309cc1b464dc",
        manifest_sha256="8b97008713d2605dce7668788ac8565a604c140203f698576c9cc298c2a0b109",
    ),
    "qm9or": BenchmarkRelease(
        revision="45c6348c1d7ba7fd463651d92c77ca3cfef45c12",
        manifest_sha256="546a16acaa87731f460ff168a98968ac5dd2871afbf15cd375b38dbd192ab87d",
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
