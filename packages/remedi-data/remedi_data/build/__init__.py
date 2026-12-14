"""Datasets: the table files with ``structures.atp`` beside them (§4.1, §6).

:func:`write_dataset` is the one writer every structure dataset goes through;
:func:`build_datasets` turns SMILES bundles into datasets by generating
conformers, then verifies every dataset
(:func:`remedi_data.format.verify.verify_dataset`); :func:`expand_to_structures`
turns a bundle's rows into one row per structure;
:func:`write_conformer_ensemble_datasets` writes a dataset again with one row
per conformer of every molecule;
:func:`write_template_conformer_store` writes the conformers it reads for the
benchmarks built from template conformers (TMC polymerization, iridium
luminescence); :func:`write_random_split_datasets` writes a dataset again with
seeded random split columns added, keeping its structures.
"""

from remedi_data.build.build import (
    CONFORMER_EMBEDDING_FAILED,
    DEFAULT_GEOMETRY_LIMITS,
    MMFF_NOT_APPLIED,
    STEREO_MISMATCH_AFTER_EMBEDDING,
    TIMINGS_FILENAME,
    BuildDatasetTask,
    BuildSummary,
    DatasetBuildConfig,
    VerifyDatasetTask,
    build_datasets,
    embed_bundle,
)
from remedi_data.build.conformer_ensembles import (
    ConformerEnsembleDatasetsConfig,
    ConformerEnsembleReport,
    ConformerEnsembleRunSummary,
    ConformerStore,
    ensemble_rows,
    write_conformer_ensemble_datasets,
)
from remedi_data.build.expansion import (
    ENANTIOMER_PARTNER_FAILED,
    ExpandedDataset,
    expand_to_structures,
)
from remedi_data.build.random_splits import (
    RandomSplitDatasetsConfig,
    RandomSplitFailure,
    RandomSplitReport,
    RandomSplitRunSummary,
    write_random_split_dataset,
    write_random_split_datasets,
)
from remedi_data.build.template_conformer_store import (
    TemplateConformerStoreConfig,
    TemplateConformerStoreSummary,
    write_template_conformer_store,
)
from remedi_data.build.write import write_dataset

__all__ = [
    "CONFORMER_EMBEDDING_FAILED",
    "DEFAULT_GEOMETRY_LIMITS",
    "ENANTIOMER_PARTNER_FAILED",
    "MMFF_NOT_APPLIED",
    "STEREO_MISMATCH_AFTER_EMBEDDING",
    "TIMINGS_FILENAME",
    "BuildDatasetTask",
    "BuildSummary",
    "ConformerEnsembleDatasetsConfig",
    "ConformerEnsembleReport",
    "ConformerEnsembleRunSummary",
    "ConformerStore",
    "DatasetBuildConfig",
    "ExpandedDataset",
    "RandomSplitDatasetsConfig",
    "RandomSplitFailure",
    "RandomSplitReport",
    "RandomSplitRunSummary",
    "TemplateConformerStoreConfig",
    "TemplateConformerStoreSummary",
    "VerifyDatasetTask",
    "build_datasets",
    "embed_bundle",
    "ensemble_rows",
    "expand_to_structures",
    "write_conformer_ensemble_datasets",
    "write_dataset",
    "write_random_split_dataset",
    "write_random_split_datasets",
    "write_template_conformer_store",
]
