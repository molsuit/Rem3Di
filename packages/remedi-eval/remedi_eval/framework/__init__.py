"""Unified, fault-tolerant evaluation framework.

One declarative :class:`EvalManifest` (model x output root x tasks) is executed
by :func:`run_manifest`, which serialises artifacts incrementally, shares
descriptor matrices across tasks (:meth:`EvalContext.descriptor_matrix`), and always writes
``manifest.yaml`` + ``status.yaml``.
"""

from remedi_data.runs.task_runner import RunReport
from remedi_eval.framework.config import EvalManifest, TaskConfig
from remedi_eval.framework.context import EvalContext
from remedi_eval.framework.runner import run_manifest
from remedi_eval.framework.tasks import (
    BenchmarkPanelConfig,
    GraphBaselinePanelConfig,
)

__all__ = [
    "BenchmarkPanelConfig",
    "EvalContext",
    "EvalManifest",
    "GraphBaselinePanelConfig",
    "RunReport",
    "TaskConfig",
    "run_manifest",
]
