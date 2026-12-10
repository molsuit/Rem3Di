"""Ranked MACE-POLAR template conformers of the TMC polymerization complexes.

The raw file is ``outputs/templating/full/relaxed.extxyz`` of the
``tmc_polymerization_dataset`` repository: one frame per relaxed template
conformer (16,770 for 849 ethylene-polymerization catalysts), ranked per
complex. Each frame's info holds ``complex_id``, ``candidate_id`` (unique per
conformer), ``rank`` (0 = best), ``charge``, ``spin`` (the multiplicity),
``intact`` (the ligand graph survived the relaxation), ``converged``,
``isomer``, ``relaxed_as``, ``dE_meV`` (above rank 0) and ``E_final_eV``.

The dataset is for unsupervised pretraining, so it carries no labels: the
polymerization activity stays in the benchmark. Conformers whose graph broke
or whose relaxation did not converge are dropped. All conformers of one
complex share a ``molecule_id``, so a molecule-level validation split keeps
them together.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from ase.io import iread
from pydantic import Field

from remedi_data.chemistry.elements import ElementSet
from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.preparation.structures.records import (
    UNREADABLE,
    DroppedRecord,
    StructureRecord,
)
from remedi_data.preparation.structures.source import StructureSourceBase

#: ``counts.dropped`` keys of the source's own quality gates.
NOT_INTACT = "ligand_graph_not_intact"
NOT_CONVERGED = "relaxation_not_converged"


def _tmc_polymerization_geometry_limits() -> GeometryLimits:
    # tmQM's limits, restricted to what MACE-POLAR covers.
    return GeometryLimits(
        max_atoms=200,
        elements=ElementSet.mace_polar,
        reject_zero_hydrogen=True,
        min_hydrogen_heavy_ratio=0.1,
        min_interatomic_distance=0.5,
    )


class TmcPolymerizationConformersSource(StructureSourceBase):
    """The ranked relaxed conformers of the TMC polymerization complexes."""

    kind: Literal["tmc_polymerization_conformers"] = "tmc_polymerization_conformers"
    dataset_id: str = "tmc_polymerization_conformers"
    description: str = (
        "Ethylene-polymerization catalysts (Cr-Ni and early metals): ranked "
        "MACE-POLAR-1-M template conformers, no labels"
    )
    conformers: Path
    geometry_limits: GeometryLimits = Field(
        default_factory=_tmc_polymerization_geometry_limits
    )

    def extra_columns(self) -> dict[str, str]:
        return {
            "complex_id": "str",
            "conformer_rank": "Int64",
            "isomer": "str",
            "relaxed_as": "str",
            "relative_energy_mev": "Float64",
            "mlip_energy": "Float64",
        }

    def molecule_key_column(self) -> str:
        return "complex_id"

    def raw_files(self) -> list[Path]:
        return [self.conformers]

    def geometry_description(self) -> str:
        return (
            "tmc_polymerization_dataset relaxed.extxyz: template conformers relaxed "
            "with MACE-POLAR-1-M, ranked per complex"
        )

    def record_count(self, work_directory: Path) -> int:
        return sum(1 for _ in iread(self.conformers, index=":"))

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        for position, frame in enumerate(
            iread(self.conformers, index=f"{start}:{stop}")
        ):
            info = frame.info
            source_key = str(info.get("candidate_id", f"frame_{start + position}"))
            try:
                intact = bool(int(info["intact"]))
                converged = bool(int(info["converged"]))
                complex_id = str(int(info["complex_id"]))
                charge = float(info["charge"])
                multiplicity = float(info["spin"])
                rank = int(info["rank"])
            except (KeyError, ValueError, TypeError):
                yield DroppedRecord(source_key=source_key, reason=UNREADABLE)
                continue
            if not intact:
                yield DroppedRecord(source_key=source_key, reason=NOT_INTACT)
                continue
            if not converged:
                yield DroppedRecord(source_key=source_key, reason=NOT_CONVERGED)
                continue
            yield StructureRecord(
                source_key=source_key,
                atomic_numbers=frame.numbers.copy(),
                positions=frame.positions.copy(),
                total_charge=charge,
                multiplicity=multiplicity,
                extras={
                    "complex_id": complex_id,
                    "conformer_rank": rank,
                    "isomer": str(info.get("isomer", "")),
                    "relaxed_as": str(info.get("relaxed_as", "")),
                    "relative_energy_mev": float(info.get("dE_meV", float("nan"))),
                    "mlip_energy": float(info.get("E_final_eV", float("nan"))),
                },
            )
