"""Check the December panel's repeated predictions, including the GPU recorded by Slurm."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from remedi_eval.predictions import read_predictions


class PredictionDifference(BaseModel):
    dataset_id: str
    split_column: str
    seed: int
    original_gpu: str
    repeat_gpu: str
    same_gpu_model: bool
    same_structures_and_folds: bool
    same_descriptor: bool
    maximum_prediction_change: float | None


def devices(logs: Path, pattern: str) -> dict[str, str]:
    result = {}
    for path in logs.glob(pattern):
        text = path.read_text(errors="replace")
        device = re.search(r"^NVIDIA ([^,]+),", text, re.MULTILINE)
        dataset = re.search(r"fine-tuning \S+ on (\S+) \(cuda\)", text)
        if device and dataset:
            result[dataset[1]] = device[1]
    return result


def compare(
    original_path: Path, repeat_path: Path, original_gpu: str, repeat_gpu: str
) -> PredictionDifference:
    original = read_predictions(original_path)
    repeat = read_predictions(repeat_path)
    metadata = original.metadata
    other = repeat.metadata
    for field in (
        "dataset_id",
        "split_column",
        "seed",
        "prediction_columns",
        "target_columns",
    ):
        if getattr(metadata, field) != getattr(other, field):
            raise ValueError(f"{field} changed in {repeat_path}")
    first = original.structure_id.argsort()
    second = repeat.structure_id.argsort()
    matched = (
        metadata.structures_sha256 == other.structures_sha256
        and np.array_equal(original.structure_id[first], repeat.structure_id[second])
        and np.array_equal(original.fold[first], repeat.fold[second])
    )
    return PredictionDifference(
        dataset_id=metadata.dataset_id,
        split_column=metadata.split_column,
        seed=metadata.seed,
        original_gpu=original_gpu,
        repeat_gpu=repeat_gpu,
        same_gpu_model=original_gpu == repeat_gpu,
        same_structures_and_folds=matched,
        same_descriptor=metadata.descriptor_identity == other.descriptor_identity,
        maximum_prediction_change=float(
            np.abs(original.y_pred[first] - repeat.y_pred[second]).max()
        )
        if matched
        else None,
    )


def main(root: Path, archive: Path) -> None:
    original = archive / "full_matched_lr_3e-4_reinitialised"
    previous = devices(archive.parents[1] / "logs", "*_1117567_*.out")
    current = devices(root / "logs", "repeat_rem3di_1232101_*.out")
    rows = []
    for path in sorted((root / "rem3di_reinitialised").glob("*/predictions/*.npz")):
        dataset = path.parents[1].name
        suffix = path.name.rsplit("__split__", 1)[1]
        (reference,) = (original / dataset / "predictions").glob(f"*__split__{suffix}")
        rows.append(
            compare(reference, path, previous[dataset], current[dataset]).model_dump()
        )
    table = pd.DataFrame(rows)
    table.to_csv(root / "repeat_predictions.csv", index=False)
    print(
        table.groupby("same_gpu_model").maximum_prediction_change.agg(
            ["count", "median", "max"]
        )
    )
    if not table.same_structures_and_folds.all() or not table.same_descriptor.all():
        raise ValueError("Inconsistent inputs across repeats")
    if len(rows) != len(list(original.glob("*/predictions/*.npz"))):
        raise SystemExit("Repeat panel incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    arguments = parser.parse_args()
    main(arguments.root, arguments.archive)
