"""The eval manifest: one output root, a list of tasks and, for a benchmark
panel, the descriptor model it evaluates.

A manifest is the single declarative yaml for one evaluation run. It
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
from remedi_eval.framework.tasks import (
    BenchmarkPanelConfig,
    GraphBaselinePanelConfig,
)

# Discriminated union of task configs; the runner and manifest are agnostic to
# membership — add a variant here and it is runnable from a manifest. The
# descriptor-space analyses are a run of their own
# (:mod:`remedi_eval.descriptor_analysis`), not a task.
TaskConfig = Annotated[
    BenchmarkPanelConfig | GraphBaselinePanelConfig, Field(discriminator="kind")
]


class EvalManifest(StrictModel):
    """One evaluation run: output root x tasks, and the model a panel evaluates."""

    # The descriptor a ``benchmark_panel`` evaluates: required with one, and
    # refused without (no other task reads it, so it would record a descriptor
    # the run never used).
    model: DescriptorConfig | None = None
    output_root: Path
    # Where computed descriptors (ECFP) are cached. Defaults to
    # ``output_root.parent / "descriptor_cache"`` so it is a sibling of the
    # per-model output dirs and survives wiping a single model's results.
    descriptor_cache_dir: Path | None = None
    tasks: list[TaskConfig] = Field(min_length=1)
    seed: int = 0
    # When True (default) a task that raises is recorded in status.yaml and the
    # run continues; set False to fail fast.
    keep_going: bool = True

    @model_validator(mode="after")
    def _one_results_table_and_the_panel_has_its_model(self) -> EvalManifest:
        """Every task writes ``benchmark/results.csv`` under ``output_root``: a
        second one would overwrite the first one's results. The model's name is
        part of its predictions' file names, beside the panel's baseline
        descriptors."""
        if len(self.tasks) > 1:
            raise ValueError(
                f"the manifest has {len(self.tasks)} tasks, which would overwrite "
                "each other's benchmark/results.csv; list every dataset_id in "
                "one task, and run a benchmark_panel and a graph_baseline_panel "
                "into output roots of their own"
            )
        panels = [task for task in self.tasks if isinstance(task, BenchmarkPanelConfig)]
        if self.model is None:
            if panels:
                raise ValueError(
                    "a benchmark_panel task evaluates the manifest's model; give one"
                )
            return self
        if not panels:
            raise ValueError(
                "the manifest names a model, but only a benchmark_panel task "
                "evaluates one; remove it"
            )
        require_file_name_parts("descriptor names", [self.model.name])
        for panel in panels:
            require_unique(
                "descriptor names (the model and the baseline descriptors)",
                [self.model.name]
                + [descriptor.name for descriptor in panel.baseline_descriptors],
            )
        return self

    def with_overrides(
        self,
        *,
        dataset_ids: list[str] | None = None,
        model_names: list[str] | None = None,
        output_root: Path | None = None,
    ) -> EvalManifest:
        """This manifest narrowed to ``dataset_ids`` and to the graph models
        named ``model_names``, and written to ``output_root``; ``None`` leaves
        any of them as it is.

        What one task of a job array runs: one dataset of the manifest into an
        output root of its own. A task that lists its ``dataset_ids`` can only
        be narrowed to some of them, so an override never runs a dataset the
        manifest does not name. ``model_names`` keeps the named models of a
        ``graph_baseline_panel``, in the manifest's order: a panel is not
        resumed, so this is how an arm added to a manifest is fitted without
        fitting the arms that already have results again.

        Raises:
            ValueError: if a dataset id is not one a task lists, a model name
                is not one a graph-baseline panel of the manifest lists (or the
                manifest has no such panel), or the narrowed manifest does not
                validate (no id, a repeated id).
        """
        updated = self.model_dump()
        if output_root is not None:
            updated["output_root"] = output_root
        if model_names is not None:
            panels = [
                (task, updated_task)
                for task, updated_task in zip(self.tasks, updated["tasks"], strict=True)
                if isinstance(task, GraphBaselinePanelConfig)
            ]
            if not panels:
                raise ValueError(
                    "the manifest has no graph_baseline_panel task, so there are "
                    f"no models to narrow to {model_names}"
                )
            for task, updated_task in panels:
                listed = [model.name for model in task.models]
                unlisted = sorted(set(model_names) - set(listed))
                if unlisted:
                    raise ValueError(
                        f"the model names {unlisted} are not among the models "
                        f"of the manifest's {task.kind} task ({listed})"
                    )
                updated_task["models"] = [
                    updated_model
                    for model, updated_model in zip(
                        task.models, updated_task["models"], strict=True
                    )
                    if model.name in model_names
                ]
        if dataset_ids is not None:
            for task, updated_task in zip(self.tasks, updated["tasks"], strict=True):
                if task.dataset_ids is not None:
                    unlisted = sorted(set(dataset_ids) - set(task.dataset_ids))
                    if unlisted:
                        raise ValueError(
                            f"the dataset ids {unlisted} are not among the "
                            f"dataset_ids of the manifest's {task.kind} task"
                        )
                updated_task["dataset_ids"] = list(dataset_ids)
        return EvalManifest.model_validate(updated)

    def descriptor_cache(self) -> Path:
        return self.descriptor_cache_dir or (
            self.output_root.parent / "descriptor_cache"
        )
