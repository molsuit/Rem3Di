"""ECFP fingerprints over a dataset's SMILES (:mod:`remedi_data.chemistry.fingerprints`).

The matrix is cached as an embeddings pair (:mod:`embeddings_file`) at
``<cache_root>/<dataset_id>/<name>.npz`` with the config's hash as
``descriptor_identity``. A pair whose ``structures_sha256`` or identity does
not match the request, or that does not read back intact, is recomputed and
overwritten (:func:`~remedi_eval.descriptors.embeddings_file.ensure_embeddings`,
under a per-pair file lock), so one name holds one variant at a time and a
stale matrix is never served.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from remedi_data.chemistry.fingerprints import morgan_fingerprints
from remedi_data.dataset import Dataset
from remedi_eval.descriptors.embeddings_file import ensure_embeddings, producer_record
from remedi_eval.descriptors.matrix import DescriptorMatrix


def smiles_per_structure(
    dataset: Dataset, smiles_column: str = "isomeric_smiles"
) -> list[str]:
    """The SMILES of every structure, in structure order.

    Raises:
        KeyError: if the table has no ``smiles_column`` (a corpus without
            SMILES, such as tmQM).
    """
    try:
        table = dataset.table(["structure_id", smiles_column])
    except pl.exceptions.ColumnNotFoundError as error:
        raise KeyError(f"{dataset.path} has no {smiles_column}") from error
    return table.sort("structure_id")[smiles_column].to_list()


class EcfpConfig(BaseModel):
    """Morgan bits as a descriptor; radius 2 is ECFP4."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ecfp"] = "ecfp"
    # Human-readable identifier used in the cache filename. Change this if you
    # change `radius` or `fingerprint_size` so different ECFP variants don't clash.
    name: str = "ecfp"
    radius: int = Field(2, ge=0)
    fingerprint_size: int = Field(2048, gt=0)
    #: Let the tetrahedral tags of the isomeric SMILES enter the bits, so two
    #: enantiomers get different fingerprints. Off for the property benchmarks;
    #: the chirality benchmarks (QM9-OR) switch it on.
    include_chirality: bool = False
    #: The table column the SMILES are read from. A dataset without SMILES in
    #: the format's sense (ChiralCat, whose frames cannot all be mapped onto a
    #: SMILES) may still carry a SMILES of each molecule as an extra column.
    smiles_column: str = Field("isomeric_smiles", min_length=1)

    def identity(self) -> str:
        """sha256 over the config: every knob that changes the matrix.

        ``name`` is a label the user picks and is free to reuse, so it cannot
        be the cache key on its own — ``radius``, ``fingerprint_size`` and
        ``include_chirality`` decide the numbers and ride in here. The
        chirality switch and the SMILES column are left out at their defaults,
        so the fingerprints cached before they existed keep their key.
        """
        excluded = set() if self.include_chirality else {"include_chirality"}
        if self.smiles_column == "isomeric_smiles":
            excluded.add("smiles_column")
        return hashlib.sha256(
            self.model_dump_json(exclude=excluded).encode()
        ).hexdigest()

    def calculate(self, dataset: Dataset) -> np.ndarray:
        """``(N, fingerprint_size)`` float32 bits, one row per structure."""
        bits = morgan_fingerprints(
            smiles_per_structure(dataset, self.smiles_column),
            layout="dense",
            radius=self.radius,
            size=self.fingerprint_size,
            include_chirality=self.include_chirality,
        )
        return bits.astype(np.float32)

    def load_matrix(
        self, dataset: Dataset, dataset_id: str, cache_root: Path
    ) -> DescriptorMatrix:
        """The fingerprint matrix in structure order, cached under ``cache_root``.

        Raises:
            FileNotFoundError: if the dataset directory carries no
                ``provenance.yaml`` to identify its contents by.
        """
        ensured = ensure_embeddings(
            cache_root,
            dataset,
            dataset_id=dataset_id,
            descriptor_name=self.name,
            descriptor_identity=self.identity(),
            compute=lambda: self.calculate(dataset),
            producer=producer_record("remedi-eval"),
        )
        return DescriptorMatrix(
            name=self.name, identity=self.identity(), values=ensured.embedding
        )
