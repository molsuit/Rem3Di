"""Compare the supervised panel to archived Rem3Di and summarize learning curves."""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, FiniteFloat

KEYS = ["dataset_id", "target_col", "metric_name", "split_column", "seed"]
SIZES = ["n_train", "n_val", "n_test"]
REPEAT = "rem3di_reinitialised"


class EpochLoss(BaseModel):
    epoch: int
    train_loss: FiniteFloat
    validation_loss: FiniteFloat


def loss_changes(path: Path, best_epoch: int) -> dict[str, float]:
    """Report within-curve changes because the training loss includes dropout."""
    history = [
        EpochLoss.model_validate(row) for row in yaml.safe_load(path.read_text())
    ]
    best = next(row for row in history if row.epoch == best_epoch)
    last = history[-1]
    return {
        "train_change_after_best": last.train_loss - best.train_loss,
        "validation_change_after_best": last.validation_loss - best.validation_loss,
    }


def scores(directory: Path, name: str) -> pd.DataFrame:
    paths = sorted(directory.glob("*/benchmark/results.csv"))
    columns = [*KEYS, *SIZES, "metric_value"]
    rows = (
        pd.concat([pd.read_csv(path, keep_default_na=False) for path in paths])
        if paths
        else pd.DataFrame(columns=columns)
    )
    rows = rows[columns].rename(columns={"metric_value": name})
    rows[name] = pd.to_numeric(rows[name], errors="coerce")
    indexed = rows.set_index(KEYS)
    if not indexed.index.is_unique:
        raise ValueError(f"Duplicate task and split keys in {directory}")
    return indexed


def audit(root: Path, archive: Path) -> int:
    panel = scores(archive / "full_matched_lr_3e-4_reinitialised", "original")
    if panel.empty:
        raise ValueError("No archived results")
    names = ["pretrained", REPEAT, "deep_set", "molecular_representation_mlp"]
    problems = []
    curves = []
    for name in names:
        directory = (
            archive / "full_matched_lr_3e-4" if name == "pretrained" else root / name
        )
        current = scores(directory, name)
        matched = current[SIZES].reindex(panel.index).eq(panel[SIZES]).all(axis=1)
        panel[name] = current[name]
        problems.append(~matched | panel[name].isna())
        if not current.index.difference(panel.index).empty:
            raise ValueError(f"Unexpected result keys in {directory}")
        for path in sorted(directory.glob("*/fits.csv")):
            for fit in pd.read_csv(path).to_dict("records"):
                history = (
                    path.parent
                    / fit["split_column"]
                    / fit["unit"]
                    / "training_losses.yaml"
                )
                if not history.exists():
                    raise FileNotFoundError(history)
                curves.append(
                    dict(model=name, **fit, **loss_changes(history, fit["best_epoch"]))
                )
    panel["repeat_difference"] = panel[REPEAT] - panel["original"]
    panel["missing_or_unmatched"] = pd.concat(problems, axis=1).any(axis=1)
    panel.to_csv(root / "paired_scores.csv")
    pd.DataFrame(curves).to_csv(root / "learning_curves.csv", index=False)
    print(panel[[*names, "original", "repeat_difference"]].count())
    print("Maximum absolute repeat difference", panel["repeat_difference"].abs().max())
    return int(panel["missing_or_unmatched"].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    arguments = parser.parse_args()
    missing = audit(arguments.root, arguments.archive)
    if missing:
        raise SystemExit(f"{missing} result rows missing or unmatched")
