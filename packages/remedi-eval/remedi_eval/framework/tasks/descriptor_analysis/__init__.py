"""Descriptor-space analysis: what a descriptor's space *looks like*.

Capacity diagnostics, UMAP projections and HDBSCAN clusters read against tmQM
chemistry, and chemiscope exports. The chemistry is in two modules:
``tmqm_chemical_features`` reads one record per structure off the geometry, and
``traits`` is the library of traits and motifs defined on that record.
This is intrinsic analysis of a descriptor matrix, not prediction evaluation.

:class:`DescriptorAnalysisConfig` (``kind: descriptor_analysis``) is the one
entry point: a task of the eval manifest that analyses the run's ``model``
descriptor (ECFP, precomputed embeddings, a Rem3Di checkpoint's embeddings)
through :meth:`EvalContext.descriptor_matrix`. The chemiscope exports need the
``descriptor-analysis`` extra.
"""

from remedi_eval.framework.tasks.descriptor_analysis.task import (
    DescriptorAnalysisConfig,
)

__all__ = ["DescriptorAnalysisConfig"]
