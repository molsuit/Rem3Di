"""One-time rewrite: point existing checkpoints at an exported MACE featurizer.

Until the MACE layers were lifted into remedi, a checkpoint's architecture yaml named
a mace-torch model file (``mace_config.model_path``, ``null`` for the MACE-OFF medium
download); now it names an exported featurizer directory
(``scripts/export_mace_featurizer.py``). The trained weights are unchanged (the
featurizer is not part of a checkpoint), but the descriptor identity
(``RemediConfig.identity``) changes once: it hashed the model file, it now hashes the
export.

For every run directory given, ``post_training_architecture_config.yaml`` and
``architecture_config.yaml`` get ``mace_config.model_path`` mapped by ``--featurizer
MODEL=EXPORT`` (``MODEL`` a model file, or ``default`` for ``null``); an export whose
recorded source sha256 differs from the model file's is refused. Prints each
checkpoint's descriptor identities before and after, and with ``--embeddings_root``
the cached embeddings whose identity is one of the old ones (they will be recomputed
on the next run; nothing is deleted). A dry run unless ``--write``, which keeps each
original as ``<name>.before_featurizer_export``.

    uv run python scripts/point_checkpoints_at_featurizer.py \\
        --featurizer /dais/u/wedigs/graph_electrostatics/MACE-POLAR-1-M.model=/dais/fs/scratch/wedigs/remedi/featurizers/mace_polar_1_m \\
        --embeddings_root /dais/fs/scratch/wedigs/remedi/eval_runs/embeddings \\
        <run directory> [<run directory> ...] [--write]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from remedi.model.checkpoint import ARCHITECTURE_FILENAME, DESCRIPTOR_IDENTITY_FILES
from remedi.model.featurizer import featurizer_identity, read_featurizer_export
from remedi_data.format import sha256_of_file
from remedi_data.yaml_io import read_yaml, yaml_text

ARCHITECTURE_FILENAMES = (ARCHITECTURE_FILENAME, "architecture_config.yaml")
BACKUP_SUFFIX = ".before_featurizer_export"
DEFAULT_MODEL = "default"
#: The identity of the MACE model when the yaml named none, before the lift.
_OLD_DEFAULT_MACE_IDENTITY = "mace-off-medium (mace-torch default)"


@dataclass(frozen=True)
class Identities:
    """A checkpoint's descriptor identities (``RemediConfig`` and ``MaceMeanConfig``)."""

    remedi: str
    mace_mean: str


def _identities(model_dir: Path, architecture: bytes, mace_identity: str) -> Identities:
    """The identities of ``RemediConfig`` and ``MaceMeanConfig`` for the checkpoint
    in ``model_dir`` with the architecture yaml ``architecture`` and the MACE
    identity ``mace_identity`` (the formula of ``remedi.embedding.calculator``)."""
    digest = hashlib.sha256()
    for filename in DESCRIPTOR_IDENTITY_FILES:
        if filename == ARCHITECTURE_FILENAME:
            file_hash = hashlib.sha256(architecture).hexdigest()
        else:
            file_hash = sha256_of_file(model_dir / filename)
        digest.update(f"{filename}:{file_hash}\n".encode())
    digest.update(f"mace_model:{mace_identity}\n".encode())
    architecture_data = yaml.safe_load(architecture) or {}
    preprocess = architecture_data.get("embedding_preprocess_config") or {}
    mace_mean = hashlib.sha256()
    mace_mean.update(b"mace_mean\n")
    mace_mean.update(f"mace_model:{mace_identity}\n".encode())
    mace_mean.update(
        f"mace_layer_indices:{preprocess.get('mace_layer_indices')}\n".encode()
    )
    return Identities(remedi=digest.hexdigest(), mace_mean=mace_mean.hexdigest())


def _old_mace_identity(model_path: str | None) -> str:
    if model_path is None:
        return _OLD_DEFAULT_MACE_IDENTITY
    return sha256_of_file(Path(model_path))


def _check_export(model: str, export: Path) -> None:
    """Refuse an export of another model than ``model``."""
    source = read_featurizer_export(export).source
    if model == DEFAULT_MODEL:
        if source.file_name != "MACE-OFF23_medium.model":
            raise ValueError(f"{export} is not MACE-OFF23 medium ({source.file_name})")
        return
    if not Path(model).is_file():
        raise FileNotFoundError(f"{model} does not exist: cannot check {export}")
    if sha256_of_file(Path(model)) != source.sha256:
        raise ValueError(f"{export} was not exported from {model}")


def rewrite_run_directory(
    run_directory: Path, featurizers: dict[str, Path], *, write: bool
) -> list[Identities]:
    """Point the run directory's architecture yamls at the exports; the old and new
    identities of its checkpoint (empty if it has no post-training yaml)."""
    identities: list[Identities] = []
    for filename in ARCHITECTURE_FILENAMES:
        path = run_directory / filename
        if not path.is_file():
            continue
        original = path.read_bytes()
        data = read_yaml(path)
        mace = (data or {}).get("mace_config")
        if mace is None:
            print(f"  {filename}: no mace_config, left alone")
            continue
        model_path = mace.get("model_path")
        key = DEFAULT_MODEL if model_path is None else str(model_path)
        if Path(key) in {Path(export) for export in featurizers.values()}:
            print(f"  {filename}: already points at {key}")
            continue
        if key not in featurizers:
            raise ValueError(f"{path}: no --featurizer for {key}")
        export = featurizers[key]
        mace["model_path"] = str(export)
        rewritten = yaml_text(data).encode()
        print(f"  {filename}: model_path {key} -> {export}")
        if filename == ARCHITECTURE_FILENAME and all(
            (run_directory / name).is_file() for name in DESCRIPTOR_IDENTITY_FILES
        ):
            old = _identities(run_directory, original, _old_mace_identity(model_path))
            new = _identities(run_directory, rewritten, featurizer_identity(export))
            print(f"    remedi identity    {old.remedi} -> {new.remedi}")
            print(f"    mace_mean identity {old.mace_mean} -> {new.mace_mean}")
            identities.append(old)
        if write:
            backup = path.with_name(path.name + BACKUP_SUFFIX)
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_bytes(rewritten)
    return identities


def invalidated_embeddings(
    embeddings_root: Path, identities: list[Identities]
) -> list[Path]:
    """The embeddings sidecars under ``embeddings_root`` whose identity is one of
    ``identities``."""
    old = {identity.remedi for identity in identities} | {
        identity.mace_mean for identity in identities
    }
    return sorted(
        sidecar
        for sidecar in embeddings_root.glob("*/*.yaml")
        if (read_yaml(sidecar) or {}).get("descriptor_identity") in old
    )


def _featurizer_mapping(entries: list[str]) -> dict[str, Path]:
    mapping = {}
    for entry in entries:
        model, separator, export = entry.partition("=")
        if not separator:
            raise ValueError(f"--featurizer {entry}: expected MODEL=EXPORT")
        _check_export(model, Path(export))
        mapping[model] = Path(export)
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_directories", type=Path, nargs="+")
    parser.add_argument(
        "--featurizer",
        action="append",
        required=True,
        help="MODEL=EXPORT: a model file (or 'default') and its exported featurizer",
    )
    parser.add_argument("--embeddings_root", type=Path, default=None)
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    featurizers = _featurizer_mapping(arguments.featurizer)
    identities: list[Identities] = []
    for run_directory in arguments.run_directories:
        print(run_directory)
        identities += rewrite_run_directory(
            run_directory, featurizers, write=arguments.write
        )
    if arguments.embeddings_root is not None:
        stale = invalidated_embeddings(arguments.embeddings_root, identities)
        print(f"{len(stale)} cached embeddings have an old identity (kept):")
        for sidecar in stale:
            print(f"  {sidecar}")
    if not arguments.write:
        print("dry run: nothing written (--write rewrites the yamls)")


if __name__ == "__main__":
    main()
