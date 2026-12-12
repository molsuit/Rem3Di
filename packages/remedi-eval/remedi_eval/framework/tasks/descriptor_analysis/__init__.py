"""Descriptor-space analysis: what a descriptor's space *looks like*.

Capacity diagnostics, distributions, UMAP/PCA projections, HDBSCAN clusters read
against tmQM chemistry and chemiscope exports. The chemistry is in two modules:
``tmqm_chemical_features`` reads one record per structure off the geometry, and
``traits`` is the library of traits and motifs defined on that record.
This is intrinsic analysis of a descriptor matrix, not prediction evaluation.

:class:`DescriptorAnalysisConfig` (``kind: descriptor_analysis``) is the one
entry point: a task of the eval manifest that analyses the run's ``model``
descriptor (ECFP, precomputed embeddings, a Rem3Di checkpoint's embeddings)
through :meth:`EvalContext.descriptor_matrix`. The chemiscope exports need the
``descriptor-analysis`` extra.
"""

from remedi_eval.framework.tasks.descriptor_analysis.analysis_tasks import (
    CapacityDiagnosticTask,
    ChemiscopeClusterTask,
    ChemiscopeProjectionTask,
    ClusterAxisAnalysisTask,
    ClusterChemicalFingerprintTask,
    ClusterGranularitySweepTask,
    DescriptorAnalysisTask,
    DescriptorDistributionTask,
    DescriptorStructureBenchmarkTask,
    HDBSCANClusterTask,
    ProjectionPlotTask,
    TopNormDescriptorsTask,
)
from remedi_eval.framework.tasks.descriptor_analysis.coloring import (
    ColorProvider,
    CoordinationNumberColor,
    DBlockColor,
    MetalCenterAtomicNumberColor,
    MetalCenterElementColor,
    NumAtomsColor,
    RegressionTargetColor,
)
from remedi_eval.framework.tasks.descriptor_analysis.context import (
    DescriptorAnalysisContext,
    DescriptorNormalizationConfig,
)
from remedi_eval.framework.tasks.descriptor_analysis.task import (
    DescriptorAnalysisConfig,
    DescriptorAnalysisError,
)
from remedi_eval.framework.tasks.descriptor_analysis.traits import (
    CHEMISTRY_TRAITS,
    MOTIFS,
    TRAITS,
    Motif,
    Trait,
    trait_values,
)

__all__ = [
    "CHEMISTRY_TRAITS",
    "MOTIFS",
    "TRAITS",
    "CapacityDiagnosticTask",
    "ChemiscopeClusterTask",
    "ChemiscopeProjectionTask",
    "ClusterAxisAnalysisTask",
    "ClusterChemicalFingerprintTask",
    "ClusterGranularitySweepTask",
    "ColorProvider",
    "CoordinationNumberColor",
    "DBlockColor",
    "DescriptorAnalysisConfig",
    "DescriptorAnalysisContext",
    "DescriptorAnalysisError",
    "DescriptorAnalysisTask",
    "DescriptorDistributionTask",
    "DescriptorNormalizationConfig",
    "DescriptorStructureBenchmarkTask",
    "HDBSCANClusterTask",
    "MetalCenterAtomicNumberColor",
    "MetalCenterElementColor",
    "Motif",
    "NumAtomsColor",
    "ProjectionPlotTask",
    "RegressionTargetColor",
    "TopNormDescriptorsTask",
    "Trait",
    "trait_values",
]
