"""The descriptor analyses that read tmQM chemistry: clusters, traits, scorecards.

Fast, GPU-free: synthetic complexes, with the (expensive) UMAP→HDBSCAN step
monkeypatched out. The feature extraction itself is tested in remedi-data.
"""

import warnings
from typing import Any, cast

import numpy as np
import pytest
from ase import Atoms

from remedi_data.chemistry.tmqm_chemical_features import (
    MetalEnvironmentFeatures,
    compute_metal_environment_features,
)
from remedi_data.dataset import Structures
from remedi_data.runs.figure import FigureResult
from remedi_data.runs.results import ChemiscopeResult, PydanticResult
from remedi_eval.descriptor_analysis import analysis_tasks
from remedi_eval.descriptor_analysis.analysis_tasks import (
    ChemiscopeClusterTask,
    ClusterAxisAnalysisTask,
    ClusterChemicalFingerprintTask,
    ClusterGranularitySweepTask,
    DescriptorStructureBenchmarkTask,
    HDBSCANClusterTask,
    _fingerprint_cluster,
    compute_hdbscan_labels,
)
from remedi_eval.descriptor_analysis.context import (
    DescriptorAnalysisContext,
)
from remedi_eval.projection import UmapConfig
from transition_metal_complexes import (
    carborane_complex,
    ferrocene,
    hexacarbonyl_complex,
    octahedral_complex,
    tetrahedral_phosphine_complex,
)


def _mef(**kw) -> MetalEnvironmentFeatures:
    base: dict[str, Any] = dict(
        metal_symbol="Fe",
        metal_block="3d",
        coordination_number=6,
        donor_set="N6",
        donor_counts={"N": 6},
        n_donor_C=0,
        n_donor_N=6,
        n_donor_O=0,
        n_donor_P=0,
        n_donor_S=0,
        n_donor_halogen=0,
        hapticity_max=0,
        n_pi_groups=0,
        n_atoms=20,
        formula="C10FeN6",
        n_B=0,
        n_C=10,
        n_N=6,
        n_O=0,
        n_P=0,
        n_S=0,
        n_halogen=0,
        is_sandwich=False,
        is_carborane=False,
    )
    base.update(kw)
    return MetalEnvironmentFeatures(**base)


def test_trait_reference_describes_a_group_by_what_it_shares_beyond_the_dataset():
    from remedi_eval.descriptor_analysis.traits import TraitReference

    oxygen = [_mef(donor_set="O6", donor_counts={"O": 6}) for _ in range(4)]
    phosphine = [
        _mef(donor_set="P4", donor_counts={"P": 4}, n_donor_P=4, coordination_number=4)
        for _ in range(4)
    ]
    reference = TraitReference(oxygen + phosphine)
    described = {item.name: item for item in reference.enriched([4, 5, 6, 7])}
    assert described["donor_set"].value == "P4"
    assert described["donor_set"].share == 1.0
    assert described["donor_set"].lift == 2.0
    assert described["phosphine"].describe() == "phosphine (100%, 2x)"
    # Every complex is iron: shared by the group, but not more than by the dataset.
    assert "metal_element" not in described
    # Half oxygen, half phosphine: nothing is shared by 80 % of the group.
    assert reference.enriched([0, 1, 4, 5]) == []
    with pytest.raises(ValueError, match="empty group"):
        reference.enriched([])


def test_fingerprint_keeps_the_donor_set_statistics():
    members = (
        [_mef(donor_set="O6")] * 2
        + [_mef(donor_set="P4")] * 2
        + [_mef(donor_set="N4")] * 2
    )
    fp = _fingerprint_cluster(0, members, top_k=5, suggested_label="mixed")
    assert fp.suggested_label == "mixed"
    assert fp.modal_donor_set_frac < 0.5
    assert fp.donor_set_entropy_bits > 1.0


def _make_ctx(molecules: list[Atoms]) -> DescriptorAnalysisContext:
    class _FakeDataset:
        def __len__(self) -> int:
            return len(molecules)

        def read_structures(self, structure_ids):
            return Structures.from_atoms(molecules).take(structure_ids)

    n = len(molecules)
    return DescriptorAnalysisContext(
        dataset=cast("Any", _FakeDataset()),
        descriptors=np.random.rand(n, 8),
        descriptors_raw=np.random.rand(n, 8),
        projection=np.random.rand(n, 2),
        cache={},
    )


def test_chemiscope_cluster_task_bundles_clusterings_and_chemistry(monkeypatch):
    mols = [
        ferrocene(),
        octahedral_complex(26, 8),
        octahedral_complex(26, 7),
        tetrahedral_phosphine_complex(),
        carborane_complex(),
        octahedral_complex(46, 8),
    ]
    labels = np.array([0, 0, 1, 1, -1, 0])
    monkeypatch.setattr(
        analysis_tasks, "compute_hdbscan_labels", lambda *a, **k: labels
    )

    ctx = _make_ctx(mols)
    task = ChemiscopeClusterTask(min_cluster_sizes=[50, 200], default_color_mcs=200)
    (result,) = task.run(ctx)

    assert isinstance(result, ChemiscopeResult)
    data = result.data
    assert len(data["structures"]) == len(mols)
    props = data["properties"]
    for key in (
        "cluster_mcs50",
        "cluster_mcs200",
        "metal",
        "is_sandwich",
        "coordination_number",
    ):
        assert key in props
    # Heavy / high-cardinality columns are dropped by default.
    assert "donor_set" not in props
    assert "formula" not in props
    # Cluster ids are stored as numerics (-1 = noise; chemiscope coerces ints
    # to floats internally) so the viewer treats them as an uncapped color
    # axis instead of a categorical one capped at ~5 unique values.
    cluster_values = props["cluster_mcs200"]["values"]
    assert cluster_values == [0, 0, 1, 1, -1, 0]
    assert all(not isinstance(v, str) for v in cluster_values)
    assert data["settings"]["map"]["color"]["property"] == "cluster_mcs200"
    # Features computed once and cached for downstream tasks.
    assert "metal_environment_features" in vars(ctx)


def test_chemiscope_heavy_properties_opt_in(monkeypatch):
    mols = [octahedral_complex(26, 8), tetrahedral_phosphine_complex()]
    monkeypatch.setattr(
        analysis_tasks,
        "compute_hdbscan_labels",
        lambda *a, **k: np.array([0, 0]),
    )
    ctx = _make_ctx(mols)
    (result,) = ChemiscopeClusterTask(
        min_cluster_sizes=[50], include_heavy_properties=True
    ).run(ctx)
    props = cast("Any", result).data["properties"]
    assert "donor_set" in props and "formula" in props and "n_P" in props


def test_cluster_fingerprint_task_outputs_labels(monkeypatch):
    mols = [octahedral_complex(26, 8) for _ in range(3)] + [
        tetrahedral_phosphine_complex() for _ in range(3)
    ]
    labels = np.array([0, 0, 0, 1, 1, 1])
    monkeypatch.setattr(
        analysis_tasks, "compute_hdbscan_labels", lambda *a, **k: labels
    )

    ctx = _make_ctx(mols)
    (result,) = ClusterChemicalFingerprintTask(min_cluster_size=2).run(ctx)
    report = cast("Any", result).obj
    assert report.n_clusters == 2
    assert report.mean_donor_set_purity == 1.0
    assert report.mean_donor_set_entropy_bits == 0.0
    by_id = {c.cluster_id: c for c in report.clusters}
    assert "dominant_donor_element=O (100%, 2x)" in by_id[0].suggested_label
    assert "dominant_donor_element=P (100%, 2x)" in by_id[1].suggested_label


def test_granularity_sweep_recommends_highest_purity(monkeypatch):
    # mcs=25 → two pure clusters; mcs=50 → one mixed cluster; mcs=100 → all noise.
    mols = [octahedral_complex(26, 8) for _ in range(4)] + [
        tetrahedral_phosphine_complex() for _ in range(2)
    ]
    by_mcs = {
        25: np.array([0, 0, 0, 0, 1, 1]),
        50: np.array([0, 0, 0, 0, 0, 0]),
        100: np.array([-1, -1, -1, -1, -1, -1]),
    }
    monkeypatch.setattr(
        analysis_tasks,
        "compute_hdbscan_labels",
        lambda *a, **k: by_mcs[k["min_cluster_size"]],
    )

    ctx = _make_ctx(mols)
    (result,) = ClusterGranularitySweepTask(min_cluster_sizes=[25, 50, 100]).run(ctx)
    report = cast("Any", result).obj

    rows = {r.min_cluster_size: r for r in report.rows}
    assert report.cluster_projection == UmapConfig(n_components=15)
    assert report.recommended_min_cluster_size == 25
    assert rows[25].mean_donor_set_purity == 1.0
    assert rows[25].mean_donor_set_entropy_bits == 0.0
    # mcs=50 lumps O6 + P4 into one cluster: purity = 4/6.
    assert rows[50].n_clusters == 1
    assert abs(rows[50].mean_donor_set_purity - 4 / 6) < 1e-9
    assert rows[50].mean_donor_set_entropy_bits > 0.0


def _two_blobs() -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.vstack(
        [rng.normal(0.0, 0.05, size=(40, 8)), rng.normal(5.0, 0.05, size=(40, 8))]
    )


def test_compute_hdbscan_labels_no_umap_runs_on_raw_descriptors():
    """Without a cluster projection HDBSCAN runs on the descriptors themselves,
    leaves them untouched, and caches the labels for the next task."""
    descriptors = _two_blobs()
    before = descriptors.copy()
    ctx = DescriptorAnalysisContext(
        dataset=cast("Any", None),
        descriptors=descriptors,
        descriptors_raw=descriptors,
        projection=None,
        cache={},
    )
    # sklearn changes HDBSCAN's ``copy`` default in 1.10; it is passed explicitly.
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        labels = compute_hdbscan_labels(
            ctx,
            projection=None,
            min_cluster_size=5,
            min_samples=None,
            cluster_selection_epsilon=0.0,
        )
    assert labels.shape == (80,)
    assert np.unique(labels[labels >= 0]).size >= 2
    assert np.mean(labels == -1) < 0.2
    np.testing.assert_array_equal(descriptors, before)
    again = compute_hdbscan_labels(
        ctx,
        projection=None,
        min_cluster_size=5,
        min_samples=None,
        cluster_selection_epsilon=0.0,
    )
    assert again is labels


def test_hdbscan_cluster_task_summarises_the_clusters_and_the_noise():
    descriptors = np.vstack([_two_blobs(), [[100.0] * 8, [-100.0] * 8]])
    ctx = DescriptorAnalysisContext(
        dataset=cast("Any", None),
        descriptors=descriptors,
        descriptors_raw=descriptors,
        projection=descriptors[:, :2],
        cache={},
    )
    figure, summary = HDBSCANClusterTask(
        cluster_projection=None, min_cluster_size=5
    ).run(ctx)

    assert isinstance(figure, FigureResult) and isinstance(summary, PydanticResult)
    report = cast("Any", summary.obj)
    assert (report.n_points, report.n_clusters, report.n_noise) == (82, 2, 2)
    assert report.noise_fraction == pytest.approx(2 / 82)
    assert sorted(report.cluster_sizes.values()) == [40, 40]
    assert report.cluster_projection is None
    with pytest.raises(ValueError, match="2D projection"):
        HDBSCANClusterTask(cluster_projection=None).run(
            DescriptorAnalysisContext(
                dataset=cast("Any", None),
                descriptors=descriptors,
                descriptors_raw=descriptors,
                projection=None,
                cache={},
            )
        )


# --- new chemical-feature tests --------------------------------------------


def test_descriptor_structure_benchmark_scorecard(monkeypatch):
    # Two clusters that perfectly partition by every chemistry axis: AMI ≈ 1.
    mols = [ferrocene() for _ in range(4)] + [
        tetrahedral_phosphine_complex() for _ in range(4)
    ]
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    monkeypatch.setattr(
        analysis_tasks, "compute_hdbscan_labels", lambda *a, **k: labels
    )
    ctx = _make_ctx(mols)
    (result,) = DescriptorStructureBenchmarkTask(
        canonical_min_cluster_size=2,
        sweep_min_cluster_sizes=[2, 4],
        pure_island_min_size=2,
    ).run(ctx)
    report = cast("Any", result).obj

    # Protocol is fully recorded for reproducibility / cross-model comparison.
    assert report.protocol.version != ""
    assert report.protocol.canonical_min_cluster_size == 2
    assert report.protocol.cluster_projection == UmapConfig(n_components=15)
    assert set(report.protocol.chemistry_axes) == {
        "donor_set",
        "ligand_motif",
        "geometry_class",
        "dominant_donor_element",
    }

    # On a perfect partition every chemistry axis hits AMI ≈ 1.
    canonical = report.canonical
    for axis in ("metal_block", "ligand_motif", "geometry_class", "donor_set"):
        assert canonical.ami_per_axis[axis] > 0.99, (
            f"{axis}: {canonical.ami_per_axis[axis]}"
        )
    assert abs(report.aggregate_chemistry_ami - 1.0) < 1e-6

    # 2 clusters x 4 members at purity 1.0 -> 2 pure islands.
    assert report.n_pure_islands["total"] == 2
    # The sweep is a separate Pareto, not the headline; both mcs values appear.
    assert {r.min_cluster_size for r in report.sweep} == {2, 4}


def test_descriptor_structure_benchmark_records_raw_variant(monkeypatch):
    # The euclidean-on-raw companion benchmark must flag use_raw_descriptors
    # in its protocol so it's never silently compared against the canonical
    # cosine scorecard.
    mols = [ferrocene() for _ in range(4)] + [
        tetrahedral_phosphine_complex() for _ in range(4)
    ]
    monkeypatch.setattr(
        analysis_tasks,
        "compute_hdbscan_labels",
        lambda *a, **k: np.array([0, 0, 0, 0, 1, 1, 1, 1]),
    )
    ctx = _make_ctx(mols)
    (result,) = DescriptorStructureBenchmarkTask(
        cluster_projection=UmapConfig(n_components=15, metric="euclidean"),
        use_raw_descriptors=True,
        canonical_min_cluster_size=2,
        sweep_min_cluster_sizes=[2],
        pure_island_min_size=2,
    ).run(ctx)
    report = cast("Any", result).obj
    assert report.protocol.use_raw_descriptors is True
    projection = report.protocol.cluster_projection
    assert isinstance(projection, UmapConfig) and projection.metric == "euclidean"


def test_descriptor_structure_benchmark_rejects_unknown_axis(monkeypatch):
    monkeypatch.setattr(
        analysis_tasks,
        "compute_hdbscan_labels",
        lambda *a, **k: np.array([0, 0, 1, 1]),
    )
    ctx = _make_ctx(
        [
            ferrocene(),
            ferrocene(),
            tetrahedral_phosphine_complex(),
            tetrahedral_phosphine_complex(),
        ]
    )
    task = DescriptorStructureBenchmarkTask(
        chemistry_axes=["donor_set", "bogus_axis"],
        canonical_min_cluster_size=2,
        sweep_min_cluster_sizes=[2],
        pure_island_min_size=2,
    )
    with pytest.raises(ValueError, match="bogus_axis"):
        task.run(ctx)


def test_axis_analysis_identifies_best_explaining_axis(monkeypatch):
    # cluster 0: four Fe ferrocenes → pure on metal/ligand_motif (sandwich)
    # cluster 1: two octahedral Fe(OH2)_6 → pure on geometry / donor element
    mols = [ferrocene() for _ in range(4)] + [
        octahedral_complex(26, 8) for _ in range(2)
    ]
    labels = np.array([0, 0, 0, 0, 1, 1])
    monkeypatch.setattr(
        analysis_tasks, "compute_hdbscan_labels", lambda *a, **k: labels
    )
    ctx = _make_ctx(mols)
    (result,) = ClusterAxisAnalysisTask(min_cluster_size=2).run(ctx)
    report = cast("Any", result).obj

    assert report.cluster_projection == UmapConfig(n_components=15)
    assert report.n_clusters == 2
    axes_by_name = {a.name: a for a in report.axes}
    # Top-ranked axis must hit perfect purity on these synthetic groups.
    assert report.axes[0].weighted_mean_purity == 1.0
    # Metal block / motif / geometry should all max out (all members identical
    # on those axes); donor_set must too (C10 for ferrocene, O6 for aqua).
    for name in ("metal_block", "ligand_motif", "geometry_class", "donor_set"):
        assert axes_by_name[name].weighted_mean_purity == 1.0
    # Per-cluster best axis is assigned.
    by_id = {c.cluster_id: c for c in report.clusters}
    assert by_id[0].best_purity == 1.0
    assert by_id[1].best_purity == 1.0


def test_coordination_number_color_finds_the_metal_anywhere():
    """tmQM does not always store the metal first: the colour must use the metal."""
    from remedi_eval.descriptor_analysis.coloring import (
        CoordinationNumberColor,
    )

    metal_first = octahedral_complex(26, 8)
    metal_last = Atoms(
        numbers=[*metal_first.numbers[1:], 26],
        positions=np.vstack([metal_first.positions[1:], metal_first.positions[:1]]),
        info={"total_charge": 0.0},
    )
    spec = CoordinationNumberColor().compute(_make_ctx([metal_first, metal_last]))
    assert np.asarray(spec.values).tolist() == [6, 6]


def test_every_cluster_task_uses_the_benchmark_seed():
    """One projection (seed included) for all cluster tasks, so they share one
    cached UMAP partition."""
    benchmark_projection = DescriptorStructureBenchmarkTask().cluster_projection
    assert benchmark_projection is not None
    assert benchmark_projection.random_state == 0
    for task in (
        ChemiscopeClusterTask(),
        ClusterAxisAnalysisTask(),
        ClusterChemicalFingerprintTask(),
        ClusterGranularitySweepTask(),
        HDBSCANClusterTask(),
    ):
        assert task.cluster_projection == benchmark_projection


def test_benchmark_scores_non_noise_points_and_reports_the_noise(monkeypatch):
    """HDBSCAN noise is not a cluster: a perfect partition of the clustered points
    scores AMI 1 whatever the noise holds; the noise fraction is reported."""
    mols = [ferrocene() for _ in range(4)] + [
        tetrahedral_phosphine_complex() for _ in range(4)
    ]
    labels = np.array([0, 0, 0, -1, 1, 1, 1, -1])
    monkeypatch.setattr(
        analysis_tasks, "compute_hdbscan_labels", lambda *a, **k: labels
    )
    (result,) = DescriptorStructureBenchmarkTask(
        canonical_min_cluster_size=2,
        sweep_min_cluster_sizes=[2],
        pure_island_min_size=2,
    ).run(_make_ctx(mols))
    assert isinstance(result, PydanticResult)
    canonical = cast("Any", result.obj).canonical
    assert canonical.noise_fraction == 0.25
    for axis in ("metal_block", "ligand_motif", "donor_set"):
        assert canonical.ami_per_axis[axis] > 0.99


def test_benchmark_with_only_noise_scores_zero(monkeypatch):
    mols = [
        ferrocene(),
        tetrahedral_phosphine_complex(),
        ferrocene(),
        tetrahedral_phosphine_complex(),
    ]
    monkeypatch.setattr(
        analysis_tasks, "compute_hdbscan_labels", lambda *a, **k: np.full(4, -1)
    )
    (result,) = DescriptorStructureBenchmarkTask(
        canonical_min_cluster_size=2,
        sweep_min_cluster_sizes=[2],
        pure_island_min_size=2,
    ).run(_make_ctx(mols))
    assert isinstance(result, PydanticResult)
    canonical = cast("Any", result.obj).canonical
    assert canonical.noise_fraction == 1.0
    assert all(value == 0.0 for value in canonical.ami_per_axis.values())


def test_ligands_are_the_pieces_left_without_the_metal():
    """Cr(CO)6 is six monodentate CO ligands on a group 6 metal."""
    from remedi_eval.descriptor_analysis.traits import (
        MOTIFS,
        TRAITS,
        ligand_identity,
        trait_values,
    )

    chromium, tungsten = compute_metal_environment_features(
        [hexacarbonyl_complex(24), hexacarbonyl_complex(74)]
    )
    assert chromium.ligand_formulas == ["CO"] * 6
    assert chromium.ligand_denticities == [1] * 6
    values = trait_values([chromium, tungsten])
    assert set(values) == set(TRAITS)
    assert values["denticity_pattern"] == ["1-1-1-1-1-1"] * 2
    assert values["periodic_group"] == ["group 6", "group 6"]
    assert values["metal_element"] == ["Cr", "W"]
    assert values["total_charge"] == ["+0", "+0"]
    assert ligand_identity(chromium) == ligand_identity(tungsten)
    assert MOTIFS["carbonyl"].present(chromium)
    assert not MOTIFS["phosphine"].present(chromium)
    with pytest.raises(KeyError, match="unknown traits"):
        trait_values([chromium], ["no_such_trait"])


def test_bipyridine_like_chelate_is_a_diimine_and_a_diamine_is_not():
    """N=C-C=N with three-coordinate carbons, against N-CH2-CH2-N."""
    from remedi_eval.descriptor_analysis.traits import MOTIFS

    def chelate(hydrogens_per_carbon: int) -> Atoms:
        numbers = [28, 7, 7, 6, 6, 17, 17]
        positions = [
            [0.0, 0.0, 0.0],
            [1.3, 1.4, 0.0],
            [-1.3, 1.4, 0.0],
            [0.72, 2.6, 0.0],
            [-0.72, 2.6, 0.0],
            [1.55, -1.55, 0.0],
            [-1.55, -1.55, 0.0],
        ]
        for carbon in (3, 4):
            x, y, _ = positions[carbon]
            if hydrogens_per_carbon == 1:
                offsets = [[0.5 if x > 0 else -0.5, 0.95, 0.0]]
            else:
                offsets = [
                    [0.3 if x > 0 else -0.3, 0.6, 0.85],
                    [0.3 if x > 0 else -0.3, 0.6, -0.85],
                ]
            for offset in offsets:
                numbers.append(1)
                positions.append([x + offset[0], y + offset[1], offset[2]])
        return Atoms(numbers=numbers, positions=positions)

    diimine, diamine = compute_metal_environment_features([chelate(1), chelate(2)])
    assert diimine.geometry_class == "square_planar"
    assert diimine.has_diimine_chelate
    assert MOTIFS["diimine_square_planar"].present(diimine)
    assert not diamine.has_diimine_chelate
    assert diimine.ligand_denticities[0] == 2
