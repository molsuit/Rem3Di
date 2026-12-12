"""Repeated k-fold splits, materialised as split columns.

Three methods, each run ``repeats`` times with ``fold_count`` rotating test folds:

- :func:`group_k_fold_split_columns` holds out whole groups (an unseen ligand
  family): no group has rows in both the test fold and the rest.
- :func:`stratified_k_fold_split_columns` spreads every stratum over the folds
  (the next member of a known family).
- :func:`stratified_group_k_fold_split_columns` does both: whole groups are
  held out, and the groups of every stratum are spread over the folds (rare
  classes whose molecules must not straddle a fold).

The valid fold is carved from the training folds the same way as the test fold
(whole groups, or a stratified share), so early stopping never sees a test
group. Column ``split__<family>__r<repeat>f<fold>`` holds ``train`` / ``valid``
/ ``test`` for one fold of one repeat; within a repeat every row is in exactly
one test fold. The columns are computed once when the dataset is built and
frozen in its table.
"""

from __future__ import annotations

import numpy as np
from pydantic import ConfigDict, Field

from remedi_data.config_models import StrictModel


class KFoldSettings(StrictModel):
    """How many folds and repeats, and how large the valid fold is."""

    model_config = ConfigDict(frozen=True)

    fold_count: int = Field(default=5, ge=2)
    repeats: int = Field(default=3, ge=1)
    #: Share of the rows outside the test fold that become the valid fold.
    valid_fraction: float = Field(default=0.15, gt=0.0, lt=1.0)
    seed: int = 0


def k_fold_column_names(family: str, settings: KFoldSettings) -> list[str]:
    """The split columns of one family, by repeat and then fold."""
    return [
        f"split__{family}__r{repeat}f{fold}"
        for repeat in range(settings.repeats)
        for fold in range(settings.fold_count)
    ]


def _columns_from_folds(
    family: str,
    repeat: int,
    test_fold: np.ndarray,
    valid_masks: list[np.ndarray],
) -> dict[str, np.ndarray]:
    columns: dict[str, np.ndarray] = {}
    for fold, valid in enumerate(valid_masks):
        values = np.full(len(test_fold), "train", dtype=object)
        values[valid] = "valid"
        values[test_fold == fold] = "test"
        columns[f"split__{family}__r{repeat}f{fold}"] = values
    return columns


def _group_folds(
    group_code: np.ndarray, fold_count: int, generator: np.random.Generator
) -> np.ndarray:
    """A fold per group with balanced row counts: the largest group first,
    ties in random order, each into the fold with the fewest rows so far."""
    group_sizes = np.bincount(group_code)
    order = generator.permutation(len(group_sizes))
    order = order[np.argsort(-group_sizes[order], kind="stable")]
    fold_of_group = np.empty(len(group_sizes), dtype=np.int64)
    fold_rows = np.zeros(fold_count, dtype=np.int64)
    for group in order:
        fold = int(np.argmin(fold_rows))
        fold_of_group[group] = fold
        fold_rows[fold] += group_sizes[group]
    return fold_of_group


def group_k_fold_split_columns(
    groups: np.ndarray, family: str, settings: KFoldSettings
) -> dict[str, np.ndarray]:
    """Split columns that hold out whole groups.

    The valid fold of a column is whole groups drawn at random from the
    training folds, as many as come closest to ``valid_fraction`` of the
    training rows.

    Raises:
        ValueError: if there are fewer groups than ``fold_count + 1``, or a
            fold leaves fewer than two groups outside its test fold (they are
            the valid and the train groups).
    """
    group_code = np.unique(np.asarray(groups).astype(str), return_inverse=True)[1]
    group_count = int(group_code.max()) + 1 if len(group_code) else 0
    if group_count < settings.fold_count + 1:
        raise ValueError(
            f"group k-fold with {settings.fold_count} folds needs at least "
            f"{settings.fold_count + 1} groups, got {group_count}"
        )
    group_sizes = np.bincount(group_code)
    columns: dict[str, np.ndarray] = {}
    for repeat in range(settings.repeats):
        generator = np.random.default_rng([settings.seed, repeat])
        fold_of_group = _group_folds(group_code, settings.fold_count, generator)
        valid_masks = []
        for fold in range(settings.fold_count):
            training_groups = generator.permutation(
                np.flatnonzero(fold_of_group != fold)
            )
            if len(training_groups) < 2:
                raise ValueError(
                    f"fold {fold} of repeat {repeat} leaves {len(training_groups)} "
                    "group outside its test fold; a valid and a train group are needed"
                )
            wanted = settings.valid_fraction * group_sizes[training_groups].sum()
            cumulative = np.cumsum(group_sizes[training_groups])
            # Whole groups: as many as come closest to the wanted share, at
            # least one and never every training group.
            taken = min(
                int(np.argmin(np.abs(cumulative - wanted))) + 1,
                len(training_groups) - 1,
            )
            valid_masks.append(np.isin(group_code, training_groups[:taken]))
        columns.update(
            _columns_from_folds(family, repeat, fold_of_group[group_code], valid_masks)
        )
    return columns


def _stratified_share(
    stratum_code: np.ndarray,
    candidates: np.ndarray,
    fraction: float,
    generator: np.random.Generator,
) -> np.ndarray:
    """A random ``fraction`` of ``candidates`` (row indices), stratum by stratum.

    The fractional rows of the strata are carried over from one stratum to the
    next, so strata too small for a whole row still add up to the fraction.
    """
    chosen: list[np.ndarray] = []
    carried = 0.0
    strata = generator.permutation(np.unique(stratum_code[candidates]))
    for stratum in strata:
        rows = generator.permutation(candidates[stratum_code[candidates] == stratum])
        exact = fraction * len(rows) + carried
        count = min(int(np.floor(exact + 1e-9)), len(rows))
        carried = exact - count
        chosen.append(rows[:count])
    return np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)


def stratified_k_fold_split_columns(
    strata: np.ndarray, family: str, settings: KFoldSettings
) -> dict[str, np.ndarray]:
    """Split columns that spread every stratum evenly over the folds.

    Within a stratum the rows are dealt to the folds in random order; each
    stratum starts where the previous one stopped, so the folds stay the same
    size and a stratum smaller than ``fold_count`` is not always in the same
    folds. The valid fold is a stratified ``valid_fraction`` of the training
    rows.

    Raises:
        ValueError: if there are fewer rows than ``fold_count``.
    """
    stratum_code = np.unique(np.asarray(strata).astype(str), return_inverse=True)[1]
    row_count = len(stratum_code)
    if row_count < settings.fold_count:
        raise ValueError(
            f"stratified k-fold with {settings.fold_count} folds needs at least "
            f"that many rows, got {row_count}"
        )
    columns: dict[str, np.ndarray] = {}
    for repeat in range(settings.repeats):
        generator = np.random.default_rng([settings.seed, repeat])
        test_fold = np.empty(row_count, dtype=np.int64)
        dealt = int(generator.integers(settings.fold_count))
        for stratum in generator.permutation(int(stratum_code.max()) + 1):
            rows = generator.permutation(np.flatnonzero(stratum_code == stratum))
            test_fold[rows] = (dealt + np.arange(len(rows))) % settings.fold_count
            dealt += len(rows)
        valid_masks = []
        for fold in range(settings.fold_count):
            valid = np.zeros(row_count, dtype=bool)
            valid[
                _stratified_share(
                    stratum_code,
                    np.flatnonzero(test_fold != fold),
                    settings.valid_fraction,
                    generator,
                )
            ] = True
            valid_masks.append(valid)
        columns.update(_columns_from_folds(family, repeat, test_fold, valid_masks))
    return columns


def _stratum_of_group(group_code: np.ndarray, stratum_code: np.ndarray) -> np.ndarray:
    """One stratum per group: the rarest stratum (by rows) among the group's rows."""
    stratum_sizes = np.bincount(stratum_code)
    # Rank 0 is the rarest stratum; ties by stratum code.
    rank_of_stratum = np.empty(len(stratum_sizes), dtype=np.int64)
    rank_of_stratum[np.lexsort((np.arange(len(stratum_sizes)), stratum_sizes))] = (
        np.arange(len(stratum_sizes))
    )
    rank_of_group = np.full(int(group_code.max()) + 1, len(stratum_sizes))
    np.minimum.at(rank_of_group, group_code, rank_of_stratum[stratum_code])
    return rank_of_group


def _stratified_group_folds(
    groups_of_stratum: list[np.ndarray],
    group_sizes: np.ndarray,
    fold_count: int,
    generator: np.random.Generator,
) -> np.ndarray:
    """A fold per group: within a stratum the largest group first, each into the
    fold with the fewest rows of the stratum so far (ties: the fold with the
    fewest rows overall, then at random)."""
    fold_of_group = np.empty(len(group_sizes), dtype=np.int64)
    fold_rows = np.zeros(fold_count, dtype=np.int64)
    for stratum in generator.permutation(len(groups_of_stratum)):
        members = generator.permutation(groups_of_stratum[stratum])
        members = members[np.argsort(-group_sizes[members], kind="stable")]
        stratum_fold_rows = np.zeros(fold_count, dtype=np.int64)
        for group in members:
            fold = int(
                np.lexsort(
                    (generator.random(fold_count), fold_rows, stratum_fold_rows)
                )[0]
            )
            fold_of_group[group] = fold
            stratum_fold_rows[fold] += group_sizes[group]
            fold_rows[fold] += group_sizes[group]
    return fold_of_group


def _leading_groups(
    ordered_groups: np.ndarray, group_sizes: np.ndarray, fraction: float
) -> np.ndarray:
    """The first groups of ``ordered_groups`` whose rows come closest to
    ``fraction`` of all its rows: at least one, and never every group."""
    if len(ordered_groups) < 2:
        return ordered_groups[:0]
    cumulative = np.cumsum(group_sizes[ordered_groups])
    taken = min(
        int(np.argmin(np.abs(cumulative - fraction * cumulative[-1]))) + 1,
        len(ordered_groups) - 1,
    )
    return ordered_groups[:taken]


def stratified_group_k_fold_split_columns(
    groups: np.ndarray, strata: np.ndarray, family: str, settings: KFoldSettings
) -> dict[str, np.ndarray]:
    """Split columns that hold out whole groups and spread every stratum over the folds.

    A group whose rows lie in several strata counts for the rarest of them.
    Within a stratum the groups are dealt largest first, each into the fold
    that holds the fewest rows of the stratum so far (ties: the fold with the
    fewest rows overall, then at random). The valid fold of a column is, for
    every stratum, whole groups drawn at random from the training folds, as
    many as come closest to ``valid_fraction`` of the stratum's training rows.

    Raises:
        ValueError: if ``groups`` and ``strata`` differ in length, or a stratum
            has fewer than ``fold_count + 1`` groups or leaves fewer than two
            of them outside a test fold (the valid and the train groups).
    """
    if len(groups) != len(strata):
        raise ValueError(
            f"groups has {len(groups)} rows and strata {len(strata)}; "
            "they must name the same rows"
        )
    if len(groups) == 0:
        raise ValueError("stratified group k-fold needs at least one row")
    group_code = np.unique(np.asarray(groups).astype(str), return_inverse=True)[1]
    stratum_names, stratum_code = np.unique(
        np.asarray(strata).astype(str), return_inverse=True
    )
    stratum_sizes = np.bincount(stratum_code)
    name_of_rank = stratum_names[
        np.lexsort((np.arange(len(stratum_sizes)), stratum_sizes))
    ]
    stratum_of_group = _stratum_of_group(group_code, stratum_code)
    group_sizes = np.bincount(group_code)
    groups_of_stratum = [
        np.flatnonzero(stratum_of_group == stratum)
        for stratum in range(len(stratum_names))
    ]
    for stratum, members in enumerate(groups_of_stratum):
        if 0 < len(members) < settings.fold_count + 1:
            raise ValueError(
                f"stratified group k-fold with {settings.fold_count} folds needs at "
                f"least {settings.fold_count + 1} groups per stratum, but stratum "
                f"{str(name_of_rank[stratum])!r} has {len(members)}"
            )
    columns: dict[str, np.ndarray] = {}
    for repeat in range(settings.repeats):
        generator = np.random.default_rng([settings.seed, repeat])
        fold_of_group = _stratified_group_folds(
            groups_of_stratum, group_sizes, settings.fold_count, generator
        )
        valid_masks = []
        for fold in range(settings.fold_count):
            valid_groups = []
            for stratum, members in enumerate(groups_of_stratum):
                training_groups = generator.permutation(
                    members[fold_of_group[members] != fold]
                )
                if len(members) and len(training_groups) < 2:
                    raise ValueError(
                        f"fold {fold} of repeat {repeat} leaves "
                        f"{len(training_groups)} group of stratum "
                        f"{str(name_of_rank[stratum])!r} outside its test fold; a "
                        "valid and a train group are needed"
                    )
                valid_groups.append(
                    _leading_groups(
                        training_groups, group_sizes, settings.valid_fraction
                    )
                )
            valid_masks.append(np.isin(group_code, np.concatenate(valid_groups)))
        columns.update(
            _columns_from_folds(family, repeat, fold_of_group[group_code], valid_masks)
        )
    return columns
