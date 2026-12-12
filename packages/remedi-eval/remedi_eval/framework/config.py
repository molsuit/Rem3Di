"""The eval manifest: one model, one output root, a list of tasks.

A manifest is the single declarative yaml for one training run's evaluation. It
binds the descriptor model, where artifacts go, the descriptor cache, and
the tasks to run (an ``Annotated`` discriminated union on ``kind``). The runner
(:func:`framework.runner.run_manifest`) executes the tasks fault-tolerantly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, model_validator

from remedi_data.config_models import (
    StrictModel,
    require_file_name_parts,
    require_unique,
)
from remedi_eval.descriptors import DescriptorConfig
from remedi_eval.framework.tasks import BenchmarkPanelConfig

# Discriminated union of task configs; the runner and manifest are agnostic to
# membership — add a variant here and it is runnable from a manifest. The
# descriptor-space analyses are a run of their own
# (:mod:`remedi_eval.descriptor_analysis`), not a task.
TaskConfig = Annotated[BenchmarkPanelConfig, Field(discriminator="kind")]


class EvalManifest(StrictModel):
    """Full evaluation of one model: model x output root x tasks."""

    model: DescriptorConfig
    output_root: Path
    # Where computed descriptors (ECFP) are cached. Defaults to
    # ``output_root.parent / "descriptor_cache"`` so it is a sibling of the
    # per-model output dirs and survives wiping a single model's results.
    descriptor_cache_dir: Path | None = None
    tasks: list[TaskConfig] = Field(default_factory=list, min_length=1)
    seed: int = 0
    # When True (default) a task that raises is recorded in status.yaml and the
    # run continues; set False to fail fast.
    keep_going: bool = True

    @model_validator(mode="after")
    def _one_benchmark_panel(self) -> EvalManifest:
        """Every panel writes ``benchmark/results.csv`` under ``output_root``:
        a second panel would overwrite the first one's results. The model's
        name is part of its predictions' file names, beside the panel's
        baseline descriptors."""
        panels = sum(isinstance(task, BenchmarkPanelConfig) for task in self.tasks)
        if panels > 1:
            raise ValueError(
                f"the manifest has {panels} benchmark_panel tasks, which would "
                "overwrite each other's benchmark/results.csv; list every "
                "dataset_id in one panel"
            )
        require_file_name_parts("descriptor names", [self.model.name])
        for task in self.tasks:
            require_unique(
                "descriptor names (the model and the baseline descriptors)",
                [self.model.name]
                + [descriptor.name for descriptor in task.baseline_descriptors],
            )
        return self

    def descriptor_cache(self) -> Path:
        return self.descriptor_cache_dir or (
            self.output_root.parent / "descriptor_cache"
        )
