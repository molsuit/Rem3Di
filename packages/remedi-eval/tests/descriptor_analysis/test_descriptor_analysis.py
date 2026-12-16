"""``run_descriptor_analysis``: the descriptor-space analyses as a run of their own.

CPU only: ECFP descriptors over a dataset written by the real ``write_dataset``.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_data.runs.figure import FigureResult
from remedi_data.runs.task_runner import MANIFEST_FILENAME, STATUS_FILENAME
from remedi_data.yaml_io import read_model, read_yaml
from remedi_eval.descriptor_analysis import (
    DescriptorAnalysisConfig,
    run_descriptor_analysis,
)
from remedi_eval.descriptor_analysis.analysis_tasks import (
    CapacityDiagnosticTask,
    ChemiscopeClusterTask,
    DescriptorStructureBenchmarkTask,
    ProjectionPlotTask,
)
from remedi_eval.descriptor_analysis.coloring import (
    NumAtomsColor,
    RegressionTargetColor,
)
from remedi_eval.descriptor_analysis.context import DescriptorAnalysisContext
from remedi_eval.descriptors import EcfpConfig
from remedi_eval.projection import UmapConfig
from testing import ACHIRAL_TEN_SMILES, write_small_dataset


def _write_corpus(root: Path) -> Path:
    write_small_dataset(
        root,
        dataset_id="corpus",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=np.linspace(0, 1, len(ACHIRAL_TEN_SMILES)),
    )
    return root / "corpus"


def _config(tmp_path: Path, **fields: Any) -> DescriptorAnalysisConfig:
    return DescriptorAnalysisConfig(
        descriptor=EcfpConfig(name="ecfp_256", fingerprint_size=256),
        dataset_path=_write_corpus(tmp_path / "datasets"),
        output_root=tmp_path / "analysis" / "ecfp_256",
        **fields,
    )


def test_a_descriptor_analysis_writes_its_artifacts_and_records_the_run(
    tmp_path: Path,
) -> None:
    """The analysis writes into ``output_root`` beside ``manifest.yaml`` (its
    config) and ``status.yaml``; the ECFP matrix is cached beside the run."""
    config = _config(tmp_path, analyses=[CapacityDiagnosticTask()])

    report = run_descriptor_analysis(config)

    assert (report.n_tasks, report.n_failed_tasks) == (1, 0)
    assert (config.output_root / "capacity_diagnostic.yaml").is_file()
    assert (
        read_model(config.output_root / MANIFEST_FILENAME, DescriptorAnalysisConfig)
        == config
    )
    assert read_yaml(config.output_root / STATUS_FILENAME)["n_failed_tasks"] == 0
    assert config.descriptor_cache() == tmp_path / "analysis" / "descriptor_cache"
    assert any(config.descriptor_cache().iterdir())


def test_an_analysis_without_its_extra_names_the_extra(monkeypatch) -> None:
    """Without chemiscope installed the chemiscope export fails naming the
    ``descriptor-analysis`` extra; the other analyses do not need it."""
    import sys

    monkeypatch.setitem(sys.modules, "chemiscope", None)
    ctx = DescriptorAnalysisContext.build(
        dataset=cast("Any", None), descriptors=np.eye(4)
    )
    ctx.projection = np.zeros((4, 2))
    with pytest.raises(ImportError, match=r"remedi-eval\[descriptor-analysis\]"):
        ChemiscopeClusterTask().run(ctx)


def test_max_structures_cuts_every_per_structure_analysis(
    tmp_path: Path, monkeypatch
) -> None:
    """With ``max_structures`` every analysis sees the same first rows: colours,
    chemiscope frames and the scorecard all have as many entries as there are
    descriptor rows, read from the dataset in one call."""
    from remedi_data.dataset import Dataset

    reads: list[int | None] = []
    original_read = Dataset.read_structures

    def counting_read_structures(self, structure_ids=None):
        reads.append(None if structure_ids is None else len(structure_ids))
        return original_read(self, structure_ids)

    monkeypatch.setattr(Dataset, "read_structures", counting_read_structures)
    # The 2D layout is the first two descriptor columns: UMAP on six rows is slow
    # and beside the point.
    monkeypatch.setattr(UmapConfig, "project", lambda self, matrix: matrix[:, :2])
    plotted: dict[str, tuple[int, int]] = {}
    original_serialize = FigureResult.serialize_to

    def recording_serialize(self, directory):
        (points,) = self.figure.axes[0].collections
        plotted[self.file_name.name] = (
            len(points.get_offsets()),
            len(points.get_array()),
        )
        return original_serialize(self, directory)

    monkeypatch.setattr(FigureResult, "serialize_to", recording_serialize)

    config = _config(
        tmp_path,
        max_structures=6,
        projection=UmapConfig(),
        analyses=[
            ProjectionPlotTask(file_name="atoms.png", color_provider=NumAtomsColor()),
            ProjectionPlotTask(
                file_name="target.png", color_provider=RegressionTargetColor()
            ),
            ChemiscopeClusterTask(
                cluster_projection=None, min_cluster_sizes=[2], default_color_mcs=2
            ),
            DescriptorStructureBenchmarkTask(
                cluster_projection=None,
                canonical_min_cluster_size=2,
                sweep_min_cluster_sizes=[2],
                pure_island_min_size=2,
            ),
        ],
    )
    report = run_descriptor_analysis(config)

    assert report.succeeded
    assert reads == [6]
    assert plotted == {"atoms.png": (6, 6), "target.png": (6, 6)}
    with gzip.open(config.output_root / "chemiscope_clusters.json.gz") as handle:
        assert len(json.load(handle)["structures"]) == 6
    scorecard = read_yaml(config.output_root / "descriptor_structure_benchmark.yaml")
    assert scorecard["n_points"] == 6


def test_a_failed_analysis_does_not_lose_the_others(tmp_path: Path) -> None:
    """The other analyses still write their artifacts; ``status.yaml`` records the
    failure and the report counts it, so the entry script exits non-zero."""
    config = _config(
        tmp_path,
        analyses=[
            # No projection configured: the plot cannot run.
            ProjectionPlotTask(file_name="atoms.png", color_provider=NumAtomsColor()),
            CapacityDiagnosticTask(),
        ],
    )

    report = run_descriptor_analysis(config)

    assert (report.n_tasks, report.n_failed_tasks) == (2, 1)
    (failed,) = [status for status in report.statuses if status.state == "failed"]
    assert failed.kind == "projection_plot"
    assert "requires a cached 2D projection" in (failed.error or "")
    assert (config.output_root / "capacity_diagnostic.yaml").is_file()


def test_capacity_plot_draws_the_configured_dead_threshold() -> None:

    rng = np.random.default_rng(0)
    descriptors = rng.normal(size=(200, 6))
    ctx = DescriptorAnalysisContext.build(
        dataset=cast("Any", None), descriptors=descriptors
    )
    results = CapacityDiagnosticTask(dead_threshold=0.35).run(ctx)
    (figure,) = [
        r.figure
        for r in results
        if isinstance(r, FigureResult) and r.file_name.name.endswith("per_dim.png")
    ]
    threshold_lines = [
        line
        for axis in figure.axes
        for line in axis.get_lines()
        if line.get_label() == "dead threshold"
    ]
    assert threshold_lines
    assert all(np.allclose(line.get_ydata(), 0.35) for line in threshold_lines)


def test_capacity_entropy_has_no_invalid_value_warnings() -> None:
    """Empty histogram bins must not produce ``0 * log(0)`` warnings."""
    import warnings

    from remedi_eval.descriptor_analysis.capacity_diagnostic import (
        run_latent_space_capacity_diagnostic,
    )

    rng = np.random.default_rng(0)
    descriptors = np.column_stack(
        [rng.normal(size=500), np.zeros(500), rng.exponential(size=500)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = run_latent_space_capacity_diagnostic(descriptors, bins=64)
    assert report.H_per_dim[1] == 0.0
    assert report.dead_dims >= 1


def test_capacity_standardisation_counts_every_independent_dimension() -> None:
    """Three independent columns on scales 1, 10 and 100: the participation
    ratio sees one dimension unless the columns are standardised."""
    from remedi_eval.descriptor_analysis.capacity_diagnostic import (
        run_latent_space_capacity_diagnostic,
    )

    descriptors = np.random.default_rng(0).normal(size=(2000, 3)) * [1.0, 10.0, 100.0]

    raw = run_latent_space_capacity_diagnostic(descriptors, bins=32)
    standardised = run_latent_space_capacity_diagnostic(
        descriptors, bins=32, standardize=True
    )

    assert raw.d_eff < 1.1
    assert standardised.d_eff > 2.9


def test_capacity_outlier_filter_drops_the_rows_above_the_norm_quantile() -> None:
    import pytest

    from remedi_eval.descriptor_analysis.capacity_diagnostic import (
        run_latent_space_capacity_diagnostic,
    )

    rng = np.random.default_rng(0)
    descriptors = np.vstack([rng.normal(size=(98, 4)), np.full((2, 4), 1e3)])

    report = run_latent_space_capacity_diagnostic(
        descriptors, bins=16, drop_outlier_quantile=0.9
    )

    norms = np.linalg.norm(descriptors, axis=1)
    assert report.norm_threshold == pytest.approx(np.quantile(norms, 0.9))
    assert report.n_dropped == int((norms > report.norm_threshold).sum())
    assert report.n_dropped >= 2
    assert report.n_samples_used + report.n_dropped == len(descriptors)
    with pytest.raises(ValueError, match="in \\(0, 1\\]"):
        run_latent_space_capacity_diagnostic(descriptors, drop_outlier_quantile=0.0)
    with pytest.raises(ValueError, match="removed too many samples"):
        run_latent_space_capacity_diagnostic(
            descriptors[:3], drop_outlier_quantile=0.01
        )
    with pytest.raises(ValueError, match="len\\(bins\\)"):
        run_latent_space_capacity_diagnostic(descriptors, bins=[8, 8])
