"""The OHECC descriptor of QM9-OR (Zhou et al., J. Chem. Inf. Model. 2025).

OHECC ("one-hot encoded Cartesian coordinates") is the source file's own
``xyz`` array of an entry, flattened: 27 atom rows of x, y, z and a one-hot
element (H, C, N, O, F), zero-padded, 216 numbers. It is neither rotation nor
permutation invariant; it is the representation the source paper fits its
random forest, XGBoost and network baselines on.

The dataset reorders the atoms to its SMILES, so the descriptor is read from
the raw file through the table's ``source_entry`` column, in the source's atom
order. A mirror-image row is the reflection in the plane x = 0 the dataset
applied to the source coordinates. The result is written as an embeddings pair
(:mod:`remedi_eval.descriptors.embeddings_file`), which the panel reads as a
``precomputed`` descriptor.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from remedi_data.dataset import Dataset
from remedi_data.format import sha256_of_file, structures_identity
from remedi_data.preparation.structures.sources.qm9or import (
    RAW_FILE_NAME,
    RAW_FILE_SHA256,
    XYZ_SHAPE,
    load_entries,
)
from remedi_eval.descriptors.embeddings_file import (
    EmbeddingsMetadata,
    producer_record,
    write_embeddings,
)


class OheccDescriptorConfig(BaseModel):
    """Where the QM9-OR dataset and raw file are and where the pair is written."""

    model_config = ConfigDict(extra="forbid")

    dataset: Path
    #: The directory that holds the pinned ``qm9-or.npy``.
    raw_directory: Path
    embeddings_root: Path
    name: str = "ohecc"


def ohecc_matrix(
    xyz_by_entry: np.ndarray, source_entry: np.ndarray, mirror_image: np.ndarray
) -> np.ndarray:
    """``(rows, 216)``: each row's source ``xyz`` array, flattened, with x
    negated on the mirror-image rows.

    ``xyz_by_entry`` is ``(entries, 27, 8)``.
    """
    matrices = np.array(xyz_by_entry[source_entry], dtype=np.float32)
    matrices[mirror_image, :, 0] *= -1.0
    return matrices.reshape(len(source_entry), -1)


def write_ohecc_descriptor(config: OheccDescriptorConfig) -> EmbeddingsMetadata:
    """Write the OHECC embeddings pair of the QM9-OR dataset.

    Raises:
        ValueError: if the raw file is not the pinned one, or the dataset is
            not a QM9-OR dataset (no ``source_entry`` / ``mirror_image``).
    """
    raw_file = config.raw_directory / RAW_FILE_NAME
    # The file is a pickle: it is loaded only when it is the pinned one.
    digest = sha256_of_file(raw_file)
    if digest != RAW_FILE_SHA256:
        raise ValueError(
            f"{raw_file} has sha256 {digest}, not the pinned {RAW_FILE_SHA256}"
        )
    dataset = Dataset.open(config.dataset)
    try:
        table = dataset.table(["structure_id", "source_entry", "mirror_image"])
    except Exception as error:
        raise ValueError(
            f"{config.dataset} is not a QM9-OR dataset: its table has no "
            "source_entry and mirror_image columns"
        ) from error
    xyz_by_entry = np.stack(
        [
            np.asarray(entry["xyz"], dtype=np.float64).reshape(XYZ_SHAPE)
            for entry in load_entries(raw_file)
        ]
    )
    embedding = ohecc_matrix(
        xyz_by_entry,
        np.asarray(table["source_entry"].to_numpy(), dtype=np.int64),
        np.asarray(table["mirror_image"].to_numpy(), dtype=bool),
    )
    return write_embeddings(
        config.embeddings_root,
        dataset_id=dataset.spec.dataset_id,
        descriptor_name=config.name,
        descriptor_identity=hashlib.sha256(
            f"ohecc:{RAW_FILE_SHA256}:mirror_x".encode()
        ).hexdigest(),
        structures_sha256=structures_identity(config.dataset),
        structure_id=np.asarray(table["structure_id"].to_numpy(), dtype=np.int64),
        embedding=embedding,
        producer=producer_record("remedi-eval"),
    )
