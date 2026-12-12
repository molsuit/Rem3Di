"""The base every structure source config derives from.

A source is a pydantic model (so a preparation config stays declarative yaml)
that also knows how to read its raw files: how many records they hold and the
records ``start:stop``. The pipeline shards on that numbering, so a source
needs a stable, cheap record order. The source object is pickled into the
worker processes, so it must stay a plain config; anything expensive to build
(an index of the SDF records) goes into ``work_directory``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.chemistry.smiles_filter import SmilesFilterConfig
from remedi_data.format import EvaluationSpec, LabelColumn
from remedi_data.preparation.structures.records import DroppedRecord, StructureRecord


class StructureSourceBase(BaseModel):
    """Fields every source shares; subclasses add a ``kind`` literal and their raw paths.

    ``smiles_filter`` set means the dataset carries SMILES derived from each
    structure (``smiles: true``, ids from the SMILES); ``None`` means it does
    not, and ids come from ``source_key``. Its ``neutralize`` and ``dedupe``
    must be off.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1)
    description: str = ""
    smiles_filter: SmilesFilterConfig | None = None
    geometry_limits: GeometryLimits = Field(default_factory=GeometryLimits)
    #: Read only the first ``limit`` records; for trial runs and the old-path checks.
    limit: int | None = Field(default=None, ge=1)

    @field_validator("smiles_filter")
    @classmethod
    def _keeps_every_structure_as_it_is(
        cls, smiles_filter: SmilesFilterConfig | None
    ) -> SmilesFilterConfig | None:
        """Refuse the two filter settings a structure cannot honour.

        Neutralising adds or removes hydrogens, so the SMILES would no longer
        describe the frame and every protonated or deprotonated structure would
        be dropped; deduplicating would need memory across records and shards,
        and conformers of one molecule are meant to be kept anyway.
        """
        if smiles_filter is None:
            return None
        refused = [
            name for name in ("neutralize", "dedupe") if getattr(smiles_filter, name)
        ]
        if refused:
            raise ValueError(
                f"a structure source keeps every structure as it is: set "
                f"{' and '.join(f'{name}: false' for name in refused)} in smiles_filter"
            )
        return smiles_filter

    def labels(self) -> list[LabelColumn]:
        """The label columns, in table order."""
        return []

    def extra_columns(self) -> dict[str, str]:
        """Extra columns besides ``source_key``: name -> pandas dtype, in table order."""
        return {}

    def evaluation(self) -> EvaluationSpec | None:
        """How the dataset is scored; ``None`` for a corpus that is only trained on."""
        return None

    def split_columns(self, table: pd.DataFrame) -> dict[str, np.ndarray]:
        """The split columns of :meth:`evaluation`, one value per row of ``table``
        (the kept structures with their labels and extra columns)."""
        return {}

    def molecule_key_column(self) -> str:
        """For a source without SMILES, the column whose value names the molecule:
        structures that share it (conformers of one complex) get one
        ``molecule_id``. ``source_key`` or an extra column."""
        return "source_key"

    def stereoisomer_key_column(self) -> str:
        """For a source without SMILES, the column whose value names the
        stereoisomer: structures that share it get one ``stereoisomer_id``.
        The molecule key by default; a source whose molecules come as several
        stereoisomers names a finer column, constant within no more than one
        molecule key."""
        return self.molecule_key_column()

    def raw_files(self) -> list[Path]:
        """The files whose sha256 goes into ``provenance.yaml``."""
        raise NotImplementedError

    def geometry_description(self) -> str:
        """Free text for ``provenance.source.geometry``."""
        raise NotImplementedError

    def record_count(self, work_directory: Path) -> int:
        """How many records the raw files hold (before ``limit``)."""
        raise NotImplementedError

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        """The records ``start:stop``. A record may yield several structures
        (conformers); every structure is counted as read."""
        raise NotImplementedError
