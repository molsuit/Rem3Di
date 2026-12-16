"""Descriptor-space analysis: what a descriptor's space *looks like*.

A descriptor benchmark: capacity diagnostics, UMAP projections and HDBSCAN
clusters scored against tmQM chemistry, and chemiscope exports. The chemistry
labels of a complex are computed with the data
(:mod:`remedi_data.chemistry.tmqm_chemical_features`); ``traits`` is the library
of traits and motifs the analyses score descriptors against.

:class:`DescriptorAnalysisConfig` with :func:`run_descriptor_analysis` is the one
entry point (``scripts/evaluation/run_descriptor_analysis.py``). The chemiscope
exports need the ``descriptor-analysis`` extra.
"""

from remedi_eval.descriptor_analysis.config import (
    DescriptorAnalysisConfig,
    run_descriptor_analysis,
)

__all__ = ["DescriptorAnalysisConfig", "run_descriptor_analysis"]
