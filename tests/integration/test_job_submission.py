"""Tests for the ablation job-submission helpers.

Covers config snapshotting and one-job-per-config submission in
``scripts/submit_job.py``. No SLURM, no GPU: submission is exercised with
``--no-submit`` or a recorded ``subprocess.run``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from remedi.configuration.dataloader_config import (
    BucketBatchSamplingConfig,
    DataLoaderConfig,
)
from remedi.configuration.training_config import (
    ClassifierTrainingConfig,
    PretrainingConfig,
)
from remedi.finetuning.config import FinetuneConfig
from remedi.training.data.mixture import (
    DatasetComponent,
    MoleculeFractionValidation,
    PretrainingDataConfig,
)
from remedi_data.yaml_io import read_model, write_model
from testing import load_script_module

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
submit_job = load_script_module(REPOSITORY_ROOT / "scripts" / "submit_job.py")


def _write_training_config(
    tmp_path: Path, name: str, *, output_base: Path, dataset_path: Path
) -> Path:
    """Write a minimal-but-valid PretrainingConfig yaml plus a dummy arch file."""
    arch = tmp_path / f"{name}_arch.yaml"
    arch.write_text("# dummy architecture config (only copied, not parsed here)\n")

    config = PretrainingConfig(
        training_name=name,
        dataloader=DataLoaderConfig(
            batch_sampling=BucketBatchSamplingConfig(max_atoms_per_batch=10500),
            num_workers=0,
        ),
        epochs=1,
        learning_rate=3e-4,
        weight_decay=1e-3,
        data=PretrainingDataConfig(
            domain="drug_like",
            components=[DatasetComponent(dataset=dataset_path)],
            validation=MoleculeFractionValidation(fraction=0.02),
        ),
        model_config_path=arch,
        output_base=output_base,
    )
    cfg_path = tmp_path / f"{name}.yaml"
    write_model(cfg_path, config)
    return cfg_path


def test_snapshot_freezes_config_and_arch(tmp_path: Path) -> None:
    output_base = tmp_path / "runs"
    cfg = _write_training_config(
        tmp_path, "run_a", output_base=output_base, dataset_path=tmp_path / "ds"
    )

    snapshot, name = submit_job.snapshot_configs(cfg, PretrainingConfig)

    assert name == "run_a"
    assert snapshot.exists()
    snap_cfg = read_model(snapshot, PretrainingConfig)
    # Snapshot is frozen inside its own training directory...
    assert snap_cfg.training_directory == snapshot.parent
    # ...and the architecture config travels with it.
    assert snap_cfg.model_config_path == snapshot.parent / "architecture_config.yaml"
    assert snap_cfg.model_config_path.exists()


def test_no_submit_snapshots_every_config(tmp_path: Path, monkeypatch, capsys) -> None:
    output_base = tmp_path / "runs"
    configs = [
        _write_training_config(
            tmp_path, f"run_{i}", output_base=output_base, dataset_path=tmp_path / "ds"
        )
        for i in range(5)
    ]

    # sbatch must never be called in --no-submit mode.
    def _no_sbatch(*args, **kwargs):  # pragma: no cover - defensive
        raise AssertionError("sbatch should not run with --no-submit")

    monkeypatch.setattr(submit_job.subprocess, "run", _no_sbatch)
    monkeypatch.setattr(
        submit_job.sys, "argv", ["submit_job.py", *map(str, configs), "--no-submit"]
    )

    submit_job.main()

    # 5 runs snapshotted -> 5 training directories under output_base.
    assert len(list(output_base.glob("*/"))) == 5
    # Stdout lists every snapshot path (one per run).
    printed = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(printed) == 5
    assert all(Path(p).exists() for p in printed)


def test_one_job_is_submitted_per_config(tmp_path: Path, monkeypatch) -> None:
    output_base = tmp_path / "runs"
    configs = [
        _write_training_config(
            tmp_path, f"run_{i}", output_base=output_base, dataset_path=tmp_path / "ds"
        )
        for i in range(3)
    ]
    commands = []
    monkeypatch.setattr(
        submit_job.subprocess, "run", lambda command, **_: commands.append(command)
    )
    monkeypatch.setattr(
        submit_job.sys,
        "argv",
        ["submit_job.py", *map(str, configs), "--group", "g", "--time", "02:00:00"],
    )
    submit_job.main()
    assert [command[1] for command in commands] == [
        f"--job-name=g_run_{i}" for i in range(3)
    ]
    assert all(command[2] == "--time=02:00:00" for command in commands)
    assert all(command[3] == "scripts/pretrain.slurm" for command in commands)


def test_a_classifier_config_is_submitted_to_the_classifier_script(
    tmp_path: Path, monkeypatch
) -> None:
    architecture = tmp_path / "architecture.yaml"
    architecture.write_text("# only copied, not parsed here\n")
    config = ClassifierTrainingConfig(
        training_name="sign",
        dataloader=DataLoaderConfig(
            batch_sampling=BucketBatchSamplingConfig(max_atoms_per_batch=5250),
            num_workers=0,
        ),
        epochs=1,
        learning_rate=3e-4,
        weight_decay=1e-3,
        dataset_path=tmp_path / "benchmark",
        label_column="positive_rotation",
        split_columns=["split__scaffold_seed0", "split__scaffold_seed1"],
        model_config_path=architecture,
        output_base=tmp_path / "runs",
    )
    config_path = tmp_path / "classifier_config.yaml"
    write_model(config_path, config)
    commands = []
    monkeypatch.setattr(
        submit_job.subprocess, "run", lambda command, **_: commands.append(command)
    )
    monkeypatch.setattr(
        submit_job.sys,
        "argv",
        ["submit_job.py", str(config_path), "--kind", "classifier", "--group", "qm9or"],
    )

    submit_job.main()

    ((_, job_name, script, snapshot),) = commands
    assert (job_name, script) == (
        "--job-name=qm9or_sign",
        "scripts/train_classifier.slurm",
    )
    frozen = read_model(Path(snapshot), ClassifierTrainingConfig)
    assert frozen.training_directory == Path(snapshot).parent
    assert frozen.split_columns == config.split_columns
    assert (REPOSITORY_ROOT / script).is_file()


# ------------------------------------------------------------- fine-tuning

submit_finetune = load_script_module(
    REPOSITORY_ROOT / "scripts" / "finetuning" / "submit_finetune.py"
)


def _finetune_config(tmp_path: Path, learning_rate: float = 3e-4) -> Path:
    config = FinetuneConfig.model_validate(
        {
            "name": "lora_rank_8",
            "model": {
                "kind": "remedi",
                "name": "tiny",
                "model_directory": str(tmp_path / "checkpoint"),
            },
            "adaptation": {"kind": "lora", "rank": 8, "alpha": 16.0},
            "data": {
                "eval_root": str(tmp_path / "datasets"),
                "dataset_ids": ["first", "second", "third"],
                "split_columns": ["split__seed1"],
                "dataloader": {
                    "batch_sampling": {"kind": "random_shuffle", "batch_size": 32}
                },
            },
            "optimisation": {
                "epochs": 4,
                "learning_rate": learning_rate,
                "head_learning_rate": 1e-3,
                "weight_decay": 1e-3,
                "early_stopping_patience": 2,
            },
            "output_root": str(tmp_path / "runs" / "lora_rank_8"),
        }
    )
    path = tmp_path / f"lora_{learning_rate}.yaml"
    write_model(path, config)
    return path


def test_finetune_configs_are_snapshotted_and_submitted_as_one_unthrottled_array(
    tmp_path: Path,
) -> None:
    snapshot, config = submit_finetune.snapshot_config(_finetune_config(tmp_path))

    assert snapshot == tmp_path / "runs" / "lora_rank_8" / "submitted_config.yaml"
    assert read_model(snapshot, type(config)) == config
    submissions = [(snapshot, config)]
    lines = submit_finetune.task_lines(submissions, 1)
    # One task per dataset: the arguments of run_finetune.py.
    assert lines == [
        f"--config {snapshot} --dataset_index {index}" for index in range(3)
    ]
    task_file = submit_finetune.write_task_file(submissions, "pilot", lines)
    assert task_file == tmp_path / "runs" / "finetune_pilot.tasks"
    assert task_file.read_text().splitlines() == lines
    command = submit_finetune.sbatch_command(
        task_file, len(lines), "pilot", "01:00:00", Path("/checkout")
    )
    # One array over every task, no concurrency limit (no "%").
    assert "--array=0-2" in command and "--job-name=finetune_pilot" in command
    assert "--chdir=/checkout" in command and "--time=01:00:00" in command
    assert command[-2:] == ["scripts/finetuning/run_finetune.slurm", str(task_file)]
    script = (REPOSITORY_ROOT / command[-2]).read_text()
    assert "--exclude=daisg301,daisg302" in script
    assert 'run_finetune.py "${TASK_ARGUMENTS[@]}"' in script

    # Writing the same tasks again is a resubmission; other tasks under the same
    # name are refused, since queued tasks read their line when they start.
    submit_finetune.write_task_file(submissions, "pilot", lines)
    with pytest.raises(ValueError, match="lists other tasks"):
        submit_finetune.write_task_file(submissions, "pilot", lines[:1])
    # Shards of the split columns multiply the tasks of every dataset.
    with pytest.raises(ValueError, match="shards do not exist"):
        submit_finetune.task_lines(submissions, 2)

    # Submitting the same fit again is a resubmission; another fit is refused.
    submit_finetune.snapshot_config(_finetune_config(tmp_path))
    with pytest.raises(ValueError, match="another fit"):
        submit_finetune.snapshot_config(_finetune_config(tmp_path, learning_rate=1e-3))
