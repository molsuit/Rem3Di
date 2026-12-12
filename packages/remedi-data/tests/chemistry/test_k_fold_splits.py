"""The repeated k-fold split columns in ``chemistry/k_fold_splits.py``."""

from __future__ import annotations

import numpy as np
import pytest

from remedi_data.chemistry.k_fold_splits import (
    KFoldSettings,
    group_k_fold_split_columns,
    k_fold_column_names,
    stratified_group_k_fold_split_columns,
    stratified_k_fold_split_columns,
)

SETTINGS = KFoldSettings(fold_count=4, repeats=2, valid_fraction=0.2, seed=3)
#: Nine groups of unequal size, 60 rows.
GROUPS = np.repeat(
    [f"group{index}" for index in range(9)], [2, 3, 4, 5, 6, 7, 8, 12, 13]
)


def _columns_of_repeat(columns: dict[str, np.ndarray], repeat: int) -> np.ndarray:
    return np.stack(
        [values for name, values in columns.items() if f"__r{repeat}f" in name]
    )


@pytest.mark.parametrize(
    "split_columns", [group_k_fold_split_columns, stratified_k_fold_split_columns]
)
def test_every_row_is_tested_once_per_repeat(split_columns) -> None:
    columns = split_columns(GROUPS, "family", SETTINGS)
    assert list(columns) == k_fold_column_names("family", SETTINGS)
    for repeat in range(SETTINGS.repeats):
        of_repeat = _columns_of_repeat(columns, repeat)
        assert set(np.unique(of_repeat)) == {"train", "valid", "test"}
        np.testing.assert_array_equal((of_repeat == "test").sum(axis=0), 1)
    assert not np.array_equal(
        _columns_of_repeat(columns, 0), _columns_of_repeat(columns, 1)
    )


@pytest.mark.parametrize(
    "split_columns", [group_k_fold_split_columns, stratified_k_fold_split_columns]
)
def test_the_columns_depend_only_on_the_seed(split_columns) -> None:
    first = split_columns(GROUPS, "family", SETTINGS)
    second = split_columns(GROUPS, "family", SETTINGS)
    other = split_columns(
        GROUPS, "family", SETTINGS.model_copy(update={"seed": SETTINGS.seed + 1})
    )
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert any(not np.array_equal(first[name], other[name]) for name in first)


def test_group_folds_keep_every_group_in_one_fold() -> None:
    columns = group_k_fold_split_columns(GROUPS, "unseen", SETTINGS)
    for values in columns.values():
        folds_of_group = {
            group: set(values[GROUPS == group]) for group in np.unique(GROUPS)
        }
        assert all(len(folds) == 1 for folds in folds_of_group.values())
        assert {"train", "valid", "test"} == set().union(*folds_of_group.values())
    # Balanced by rows, not by groups: no test fold is far from a quarter.
    test_rows = [(values == "test").sum() for values in columns.values()]
    assert min(test_rows) >= 12 and max(test_rows) <= 18


def test_group_folds_need_a_group_for_every_fold_and_one_more() -> None:
    with pytest.raises(ValueError, match="at least 5 groups"):
        group_k_fold_split_columns(GROUPS[:14], "unseen", SETTINGS)


def test_stratified_folds_spread_every_stratum() -> None:
    columns = stratified_k_fold_split_columns(GROUPS, "within", SETTINGS)
    for values in columns.values():
        assert (values == "test").sum() == 15
        assert (values == "valid").sum() == 9  # 20 % of the 45 training rows
        for group in np.unique(GROUPS):
            of_group = values[GROUPS == group]
            expected = len(of_group) / SETTINGS.fold_count
            assert abs((of_group == "test").sum() - expected) < 1


def test_stratified_folds_need_a_row_per_fold() -> None:
    with pytest.raises(ValueError, match="at least"):
        stratified_k_fold_split_columns(GROUPS[:3], "within", SETTINGS)


#: 40 groups of one to three rows; the last six groups hold the rare stratum.
STRATIFIED_GROUPS = np.repeat(
    [f"group{index}" for index in range(40)], [1, 2, 3, 2] * 10
)
STRATA = np.where(
    np.isin(STRATIFIED_GROUPS, [f"group{index}" for index in range(34, 40)]),
    "rare",
    "common",
)


def test_stratified_group_folds_hold_out_whole_groups_of_every_stratum() -> None:
    columns = stratified_group_k_fold_split_columns(
        STRATIFIED_GROUPS, STRATA, "family", SETTINGS
    )
    assert list(columns) == k_fold_column_names("family", SETTINGS)
    for repeat in range(SETTINGS.repeats):
        of_repeat = _columns_of_repeat(columns, repeat)
        np.testing.assert_array_equal((of_repeat == "test").sum(axis=0), 1)
    for values in columns.values():
        for group in np.unique(STRATIFIED_GROUPS):
            assert len(set(values[STRATIFIED_GROUPS == group])) == 1
        for stratum in ("rare", "common"):
            assert set(values[STRATA == stratum]) == {"train", "valid", "test"}
    again = stratified_group_k_fold_split_columns(
        STRATIFIED_GROUPS, STRATA, "family", SETTINGS
    )
    for name in columns:
        np.testing.assert_array_equal(columns[name], again[name])


def test_a_group_in_two_strata_counts_for_the_rarer_one() -> None:
    strata = STRATA.copy()
    # One row of a three-row common group becomes rare: seven rare groups.
    strata[np.flatnonzero(STRATIFIED_GROUPS == "group2")[0]] = "rare"
    settings = KFoldSettings(fold_count=7, repeats=1, valid_fraction=0.2, seed=0)
    with pytest.raises(ValueError, match="stratum 'rare' has 7"):
        stratified_group_k_fold_split_columns(
            STRATIFIED_GROUPS, strata, "family", settings
        )
    settings = KFoldSettings(fold_count=6, repeats=1, valid_fraction=0.2, seed=0)
    columns = stratified_group_k_fold_split_columns(
        STRATIFIED_GROUPS, strata, "family", settings
    )
    for values in columns.values():
        assert "test" in set(values[strata == "rare"])


def test_stratified_group_folds_refuse_a_stratum_with_too_few_groups() -> None:
    with pytest.raises(ValueError, match=r"needs at\s+least 5 groups per stratum"):
        stratified_group_k_fold_split_columns(
            STRATIFIED_GROUPS,
            np.where(STRATIFIED_GROUPS == "group0", "lonely", "common"),
            "family",
            SETTINGS,
        )
    with pytest.raises(ValueError, match="must name the same rows"):
        stratified_group_k_fold_split_columns(
            STRATIFIED_GROUPS, STRATA[:-1], "family", SETTINGS
        )
