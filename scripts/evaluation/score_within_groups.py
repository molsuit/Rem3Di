"""Within-group scores of a panel run on a dataset with k-fold split families.

Scores the test fold of every predictions file of ``--run`` for the dataset
with R2, Spearman, RMSE and, for every ``--group-columns`` column, the pairwise
concordance and R2 inside the column's groups; writes
``within_group_fold_scores.csv`` (one row per fold) and
``within_group_scores.csv`` (per split family) into the run's ``benchmark``
directory and prints the family table.

``--dataset`` is the dataset with one structure per molecule, which the
predictions are keyed by and checked against; for a run on its conformer
ensembles add ``--other-structures``.

Usage::

    uv run python scripts/evaluation/score_within_groups.py \
        --run /dais/fs/scratch/wedigs/remedi/eval_runs/tmc_polymerization/baselines \
        --dataset benchmark_data/datasets/tmc_polymerization \
        --group-columns condition_group scheme_id
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from remedi_eval.aggregate.grouped_scores import (
    CELL_COLUMNS,
    family_scores,
    fold_scores,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--group-columns", nargs="+", required=True)
    parser.add_argument(
        "--other-structures",
        action="store_true",
        help="the predictions were made on other structures of the dataset's rows",
    )
    arguments = parser.parse_args(argv)
    scores = fold_scores(
        arguments.run,
        arguments.dataset,
        arguments.group_columns,
        same_structures=not arguments.other_structures,
    )
    summary = family_scores(scores)
    output = arguments.run / "benchmark"
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "within_group_fold_scores.csv", index=False)
    summary.to_csv(output / "within_group_scores.csv", index=False)
    wide = summary.pivot_table(index=CELL_COLUMNS, columns="metric", values="mean")
    print(wide.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
