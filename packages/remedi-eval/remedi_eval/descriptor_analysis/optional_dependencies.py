"""The ``descriptor-analysis`` extra: chemiscope.

It is imported where it is used, so the analyses that do not need it run on a
base install; an analysis that needs it fails with an error naming the extra.
"""

from __future__ import annotations

DESCRIPTOR_ANALYSIS_EXTRA = "descriptor-analysis"


def missing_extra_error(module_name: str, error: ImportError) -> ImportError:
    """The error to raise (``from error``) when ``module_name`` is not installed."""
    return ImportError(
        f"{module_name} is not installed ({error}); this descriptor analysis needs "
        f"the {DESCRIPTOR_ANALYSIS_EXTRA!r} extra: "
        f"pip install 'remedi-eval[{DESCRIPTOR_ANALYSIS_EXTRA}]'"
    )
