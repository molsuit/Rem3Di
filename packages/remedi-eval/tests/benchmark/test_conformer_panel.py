"""The benchmark panel on a conformer-ensemble dataset, end to end.

A ten-molecule regression dataset is written twice: with one structure per
molecule (the source) and with one row per conformer (the ensemble, through
``write_conformer_ensemble_datasets``). A precomputed descriptor gives every
conformer its own embedding. The panel then runs every strategy; its
predictions are keyed by the source rows, so they check against the source
dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remedi_data.build import (
    ConformerEnsembleDatasetsConfig,
    write_conformer_ensemble_datasets,
)
from remedi_data.format import EvalMetric, LabelColumn, TaskType, structures_identity
from remedi_eval.aggregate.collect import collect_predictions
from remedi_eval.aggregate.config import ArmConfig, ComparisonConfig
from remedi_eval.benchmark.conformers import (
    ConformerFilter,
    EmbeddingMean,
    EnsembleLoss,
    PredictionMean,
    SingleConformer,
)
from remedi_eval.benchmark.learners import (
    LightGBMLearner,
    LinearLearner,
    MlpLearner,
)
from remedi_eval.descriptors import (
    PrecomputedEmbeddingsConfig,
    producer_record,
    write_embeddings,
)
from remedi_eval.framework import BenchmarkPanelConfig, EvalManifest, run_manifest
from remedi_eval.predictions import (
    PredictionsError,
    check_predictions,
    read_predictions,
)
from remedi_eval.protocol import load_benchmark
from testing import ACHIRAL_TEN_SMILES, embed_frame, write_small_dataset

DATASET_ID = "tiny"
DESCRIPTOR = "toy_3d"
CONFORMERS_PER_MOLECULE = [3, 2, 1, 4, 2, 2, 3, 1, 2, 2]
TARGETS = np.linspace(-1.0, 1.0, 10)
CPU_MLP = MlpLearner(
    hidden_dims=[8], max_epochs=5, batch_size=4, device="cpu", allow_cpu_mlp=True
)
STRATEGIES = [
    SingleConformer(name="lowest"),
    SingleConformer(name="reference", choose="reference"),
    SingleConformer(name="random_1", choose="random", conformer_seed=1),
    EmbeddingMean(),
    PredictionMean(),
    EnsembleLoss(),
]


@pytest.fixture(scope="module")
def roots(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The source datasets, the ensemble datasets and the embeddings of both."""
    root = tmp_path_factory.mktemp("conformer_panel")
    source_root, ensemble_root = root / "source", root / "ensembles"
    write_small_dataset(
        source_root,
        dataset_id=DATASET_ID,
        labels=[LabelColumn(name="value", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=TARGETS.reshape(-1, 1),
    )
    store = root / "store"
    store.mkdir()
    records = []
    for molecule, count in enumerate(CONFORMERS_PER_MOLECULE):
        for conformer in range(count):
            atoms = embed_frame(ACHIRAL_TEN_SMILES[molecule], seed=conformer + 1)
            records.append(
                {
                    "molecule_index": np.uint32(molecule),
                    "relative_energy": 0.4 * conformer,
                    "conformer_source": "reference" if conformer == 1 else "generated",
                    "atomic_numbers": atoms.get_atomic_numbers().astype(np.uint8),
                    "positions": atoms.get_positions().astype(np.float32).reshape(-1),
                }
            )
    pd.DataFrame(records).to_parquet(store / "chunk_0000.parquet")
    rows_file = root / "rows.parquet"
    pd.DataFrame(
        {
            "dataset_id": DATASET_ID,
            "structure_id": np.arange(10),
            "molecule_index": np.arange(10, dtype=np.uint32),
        }
    ).to_parquet(rows_file)
    summary = write_conformer_ensemble_datasets(
        ConformerEnsembleDatasetsConfig(
            source_root=source_root,
            conformer_directory=store,
            rows_file=rows_file,
            output_root=ensemble_root,
            dataset_ids=[DATASET_ID],
            description="Seeded test conformers.",
            workers=1,
        )
    )
    assert summary.failures == []

    embeddings_root = root / "embeddings"
    generator = np.random.default_rng(0)
    molecule_of_row = np.repeat(np.arange(10), CONFORMERS_PER_MOLECULE)
    embedding = np.stack(
        [
            TARGETS[molecule_of_row]
            + 0.05 * generator.normal(size=len(molecule_of_row)),
            generator.normal(size=len(molecule_of_row)),
            np.ones(len(molecule_of_row)),
        ],
        axis=1,
    )
    write_embeddings(
        embeddings_root,
        dataset_id=DATASET_ID,
        descriptor_name=DESCRIPTOR,
        descriptor_identity="toy",
        structures_sha256=structures_identity(ensemble_root / DATASET_ID),
        structure_id=np.arange(len(embedding)),
        embedding=embedding,
        producer=producer_record("remedi-eval"),
    )
    return {
        "root": root,
        "source": source_root,
        "ensembles": ensemble_root,
        "embeddings": embeddings_root,
    }


def _run(roots: dict[str, Path], name: str, panel: BenchmarkPanelConfig) -> Path:
    output_root = roots["root"] / "runs" / name
    report = run_manifest(
        EvalManifest(
            model=PrecomputedEmbeddingsConfig(
                name=DESCRIPTOR, embeddings_root=roots["embeddings"]
            ),
            output_root=output_root,
            tasks=[panel],
            keep_going=False,
        )
    )
    assert report.n_failed == 0
    return output_root


@pytest.fixture(scope="module")
def ensemble_run(roots: dict[str, Path]) -> Path:
    return _run(
        roots,
        "ensemble",
        BenchmarkPanelConfig(
            eval_root=roots["ensembles"],
            learners=[
                LinearLearner(),
                CPU_MLP,
                LightGBMLearner(n_estimators=5, min_child_samples=1),
            ],
            conformer_strategies=STRATEGIES,
        ),
    )


def test_every_learner_runs_the_strategies_it_supports(ensemble_run: Path) -> None:
    results = pd.read_csv(ensemble_run / "benchmark" / "results.csv")
    cells = set(
        zip(results["conformer_strategy"], results["learner_name"], strict=True)
    )
    one_row = {"lowest", "reference", "random_1", "embedding_mean"}
    expected = {
        *(
            (strategy, learner)
            for strategy in one_row
            for learner in ("linear", "mlp", "lightgbm")
        ),
        ("prediction_mean", "linear"),
        ("prediction_mean", "mlp"),
        ("ensemble_loss", "mlp"),
    }
    assert cells == expected
    assert not (ensemble_run / "benchmark" / "failures.yaml").exists()
    # Molecules are counted, not conformers, whatever the strategy.
    assert results[
        ["n_train", "n_val", "n_test"]
    ].drop_duplicates().values.tolist() == [[6, 2, 2]]
    assert np.isfinite(results["metric_value"]).all()


def test_predictions_are_keyed_by_the_source_rows(
    roots: dict[str, Path], ensemble_run: Path
) -> None:
    source = load_benchmark(roots["source"] / DATASET_ID)
    ensemble = load_benchmark(roots["ensembles"] / DATASET_ID)
    index = pd.read_csv(ensemble_run / "predictions" / "index.csv")
    assert len(index) == 15
    assert set(index["conformer_strategy"]) == {
        strategy.name for strategy in STRATEGIES
    }
    for file_name in index["file_name"]:
        predictions = read_predictions(ensemble_run / file_name)
        assert predictions.metadata.conformer_strategy_identity is not None
        assert predictions.metadata.structures_sha256 == structures_identity(
            ensemble.path
        )
        partition = check_predictions(predictions, source, same_structures=False)
        assert len(partition.test) == 2
        with pytest.raises(PredictionsError, match="made on structures"):
            check_predictions(predictions, source)
        with pytest.raises(PredictionsError, match="conformer-ensemble dataset"):
            check_predictions(predictions, ensemble, same_structures=False)


def test_the_statistics_table_describes_every_strategy(ensemble_run: Path) -> None:
    statistics = pd.read_csv(
        ensemble_run / "benchmark" / "conformer_statistics.csv"
    ).set_index("conformer_strategy")
    assert set(statistics.index) == {strategy.name for strategy in STRATEGIES}
    assert (statistics["molecules"] == 10).all()
    assert (statistics["molecules_with_one_conformer"] == 2).all()
    np.testing.assert_allclose(statistics["mean_conformers_available"], 2.2)
    assert statistics.loc["lowest", "mean_conformers_used"] == 1.0
    assert statistics.loc["embedding_mean", "mean_conformers_used"] == pytest.approx(
        2.2
    )
    assert statistics.loc["reference", "reference_fallbacks"] == 2
    sensitivity = statistics["conformer_sensitivity"]
    assert sensitivity.nunique() == 1 and 0.0 < sensitivity.iloc[0] < 1.0


def test_a_filter_down_to_one_conformer_makes_every_strategy_the_single_one(
    roots: dict[str, Path],
) -> None:
    run = _run(
        roots,
        "filtered",
        BenchmarkPanelConfig(
            eval_root=roots["ensembles"],
            learners=[LinearLearner()],
            conformer_strategies=[
                SingleConformer(name="lowest"),
                EmbeddingMean(),
                PredictionMean(),
            ],
            conformer_filter=ConformerFilter(maximum_conformers=1),
        ),
    )
    results = pd.read_csv(run / "benchmark" / "results.csv")
    assert len(results) == 3
    np.testing.assert_allclose(
        results["metric_value"], results["metric_value"].iloc[0], atol=1e-9
    )


def test_the_reference_conformer_is_chosen_before_the_filter(
    roots: dict[str, Path],
) -> None:
    """A filter that drops the reference structure must not turn ``reference``
    into ``lowest``: the fallbacks stay those of the unfiltered ensembles."""
    reference = SingleConformer(name="reference", choose="reference")
    fallbacks = {}
    for name, conformer_filter in (
        ("reference_unfiltered", ConformerFilter()),
        ("reference_filtered", ConformerFilter(maximum_conformers=1)),
    ):
        run = _run(
            roots,
            name,
            BenchmarkPanelConfig(
                eval_root=roots["ensembles"],
                learners=[LinearLearner()],
                conformer_strategies=[reference],
                conformer_filter=conformer_filter,
            ),
        )
        statistics = pd.read_csv(run / "benchmark" / "conformer_statistics.csv")
        results = pd.read_csv(run / "benchmark" / "results.csv")
        fallbacks[name] = (
            int(statistics["reference_fallbacks"].iloc[0]),
            float(results["metric_value"].iloc[0]),
        )
    assert fallbacks["reference_filtered"] == fallbacks["reference_unfiltered"]
    assert fallbacks["reference_filtered"][0] == 2


@pytest.mark.slow
def test_cells_in_worker_processes_give_the_results_of_the_serial_panel(
    roots: dict[str, Path],
) -> None:
    """``cell_workers`` changes where a CPU cell is fitted and nothing else."""
    results = {}
    for name, cell_workers in (("serial", 1), ("workers", 2)):
        run = _run(
            roots,
            name,
            BenchmarkPanelConfig(
                eval_root=roots["ensembles"],
                learners=[LinearLearner(), CPU_MLP],
                conformer_strategies=[
                    SingleConformer(name="lowest"),
                    PredictionMean(),
                ],
                cell_workers=cell_workers,
            ),
        )
        frame = pd.read_csv(run / "benchmark" / "results.csv")
        index = pd.read_csv(run / "predictions" / "index.csv")
        assert len(index) == len(frame) == 4
        results[name] = frame.sort_values(
            ["conformer_strategy", "learner_name"], ignore_index=True
        )
    pd.testing.assert_frame_equal(results["serial"], results["workers"])


def test_a_panel_without_strategies_scores_the_one_structure_of_a_molecule(
    roots: dict[str, Path], tmp_path: Path
) -> None:
    """The source dataset through the default strategy: today's cells, named ``single``."""
    source = roots["source"] / DATASET_ID
    embeddings_root = tmp_path / "embeddings"
    write_embeddings(
        embeddings_root,
        dataset_id=DATASET_ID,
        descriptor_name=DESCRIPTOR,
        descriptor_identity="toy",
        structures_sha256=structures_identity(source),
        structure_id=np.arange(10),
        embedding=np.stack([TARGETS, np.ones(10)], axis=1),
        producer=producer_record("remedi-eval"),
    )
    output_root = tmp_path / "run"
    report = run_manifest(
        EvalManifest(
            model=PrecomputedEmbeddingsConfig(
                name=DESCRIPTOR, embeddings_root=embeddings_root
            ),
            output_root=output_root,
            tasks=[
                BenchmarkPanelConfig(
                    eval_root=roots["source"], learners=[LinearLearner()]
                )
            ],
            keep_going=False,
        )
    )
    assert report.n_failed == 0
    results = pd.read_csv(output_root / "benchmark" / "results.csv")
    assert results["conformer_strategy"].tolist() == ["single"]
    (file_name,) = pd.read_csv(output_root / "predictions" / "index.csv")["file_name"]
    assert "__single__linear__" in file_name
    predictions = read_predictions(output_root / file_name)
    check_predictions(predictions, load_benchmark(source))
    statistics = pd.read_csv(output_root / "benchmark" / "conformer_statistics.csv")
    assert statistics["mean_conformers_available"].tolist() == [1.0]
    assert statistics["conformer_sensitivity"].tolist() == [0.0]


def test_an_arm_names_its_conformer_strategy(
    roots: dict[str, Path], ensemble_run: Path, tmp_path: Path
) -> None:
    config = ComparisonConfig(
        run_roots=[ensemble_run],
        eval_root=roots["source"],
        same_structures=False,
        output_root=tmp_path / "comparison",
        arms=[
            ArmConfig(
                descriptor_name=DESCRIPTOR,
                learner_name="linear",
                conformer_strategy="lowest",
            ),
            ArmConfig(
                descriptor_name=DESCRIPTOR,
                learner_name="mlp",
                conformer_strategy="ensemble_loss",
            ),
        ],
    )
    collected = collect_predictions(config)
    assert [arm.label for arm in collected.arms] == [
        f"{DESCRIPTOR} + lowest + linear",
        f"{DESCRIPTOR} + ensemble_loss + mlp",
    ]
    assert len(collected.by_dataset[DATASET_ID]) == 2
    every_arm = collect_predictions(config.model_copy(update={"arms": None}))
    assert len(every_arm.arms) == 15


def test_a_strategy_no_learner_can_fit_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no learner of the panel can fit"):
        BenchmarkPanelConfig(
            eval_root=tmp_path,
            learners=[LightGBMLearner()],
            conformer_strategies=[SingleConformer(), PredictionMean()],
        )
    with pytest.raises(ValueError, match="occur more than once"):
        BenchmarkPanelConfig(
            eval_root=tmp_path,
            learners=[LinearLearner()],
            conformer_strategies=[SingleConformer(), SingleConformer(choose="random")],
        )
