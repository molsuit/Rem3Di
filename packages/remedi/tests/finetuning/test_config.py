"""The fine-tuning config: its validators and the learner identity."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from remedi.finetuning.config import FinetuneConfig, LoraAdaptationConfig


def test_a_finetune_config_refuses_what_would_break_a_run() -> None:
    base = {
        "name": "arm",
        "model": {"kind": "remedi", "name": "tiny", "model_directory": "run"},
        "adaptation": {"kind": "lora", "rank": 8, "alpha": 16.0},
        "data": {
            "eval_root": "datasets",
            "dataset_ids": ["first"],
            "split_columns": ["split__seed1"],
            "dataloader": {
                "batch_sampling": {"kind": "random_shuffle", "batch_size": 32}
            },
        },
        "optimisation": {
            "epochs": 4,
            "learning_rate": 3e-4,
            "head_learning_rate": 1e-3,
            "weight_decay": 1e-3,
            "early_stopping_patience": 2,
        },
        "output_root": "runs",
    }
    config = FinetuneConfig.model_validate(base)
    assert config.learner_kind == "finetune_lora"
    assert isinstance(config.adaptation, LoraAdaptationConfig)
    assert [target.value for target in config.adaptation.targets] == [
        "attention",
        "feed_forward",
        "aggregator",
    ]

    def changed(**update) -> dict:
        return {**base, **update}

    for invalid, message in [
        (
            changed(model={**base["model"], "featurizer_directory": "mace"}),
            "featurizer_directory",
        ),
        (
            changed(model={"kind": "training_run", "name": "tiny", "directory": "run"}),
            "training_run",
        ),
        # The adapters of a run labelled lora would never train.
        (
            changed(adaptation={**base["adaptation"], "head_only_epochs": 4}),
            "head_only_epochs",
        ),
        (changed(adaptation={**base["adaptation"], "rank": 0}), "rank"),
        (
            changed(adaptation={**base["adaptation"], "targets": []}),
            "targets",
        ),
        (
            changed(
                adaptation={**base["adaptation"], "targets": ["attention", "attention"]}
            ),
            "repeat",
        ),
        (
            changed(adaptation={**base["adaptation"], "targets": ["pair_transition"]}),
            "targets",
        ),
        # Names become fields of the predictions file names, joined by "__".
        (changed(name="lora__rank_8"), "usable name"),
        (
            changed(model={"kind": "remedi", "name": "a/b", "model_directory": "run"}),
            "usable name",
        ),
        (changed(data={**base["data"], "dataset_ids": ["a", "a"]}), "repeat"),
    ]:
        with pytest.raises(ValidationError, match=message):
            FinetuneConfig.model_validate(invalid)

    # What changes a fit changes the identity; where it is written does not.
    def identity(**update) -> str:
        return FinetuneConfig.model_validate(changed(**update)).learner_identity()

    assert identity(output_root="elsewhere") == config.learner_identity()
    assert (
        identity(data={**base["data"], "dataset_ids": ["second"]})
        == config.learner_identity()
    )
    assert identity(compile=True) == config.learner_identity()
    assert identity(seed=1) != config.learner_identity()
    assert (
        identity(adaptation={**base["adaptation"], "rank": 4})
        != config.learner_identity()
    )
