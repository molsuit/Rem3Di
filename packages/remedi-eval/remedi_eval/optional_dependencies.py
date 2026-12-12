"""The optional extras of ``remedi-eval`` and the error that names a missing one.

A package of an extra is imported where it is used, so everything that does not
need it runs on a base install; what needs it fails with an error naming the
extra to install.
"""

from __future__ import annotations

#: chemiscope, for the chemiscope exports of the descriptor analyses.
DESCRIPTOR_ANALYSIS_EXTRA = "descriptor-analysis"
#: molecular_mpnn (the D-MPNN), for the graph-baseline panel.
GRAPH_BASELINES_EXTRA = "graph-baselines"


def missing_extra_error(
    module_name: str, extra: str, error: ImportError
) -> ImportError:
    """The error to raise (``from error``) when ``module_name`` of ``extra`` is
    not installed."""
    return ImportError(
        f"{module_name} is not installed ({error}); it comes with the {extra!r} "
        f"extra: pip install 'remedi-eval[{extra}]'"
    )
