"""Literature train/valid/test splitters, materialized into the dataset.

The SMILES preparers freeze a fixed test fold (:func:`scaffold_test_mask` or a
shipped one) plus seeded scaffold train/valid partitions
(:func:`fixed_test_seeded_split_columns`). :func:`random_split_columns` writes
the seeded random partition the published MoleculeNet regression baselines use,
as extra columns beside the scaffold ones; it is for comparison with those
numbers, not the default.

`deepchem_scaffold_split` is the genuinely valuable piece salvaged from the
junior eval001 panel: a faithful, deterministic re-implementation of
``deepchem.splits.ScaffoldSplitter.split`` (no 300 MB deepchem / TF dep). It
matches the MolCLR / Uni-Mol / GraphMVP / GEM / MoLFormer-XL scaffold-split
convention. Splits are computed once at ingest from the canonical SMILES that
go into the dataset and stored in the table's split columns.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(
    smiles: str, include_chirality: bool = True, generic: bool = False
) -> str | None:
    """The Bemis-Murcko scaffold SMILES; ``""`` for an acyclic molecule.

    ``generic`` strips the scaffold to its framework (every atom carbon, every
    bond single). ``None`` if the SMILES does not parse or RDKit fails on the
    scaffold (it raises ``RuntimeError`` or ``ValueError`` from its C++ layer on
    some molecules that parse); callers treat both as a molecule without a
    usable scaffold.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
        if generic:
            scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
        return Chem.MolToSmiles(scaffold, isomericSmiles=include_chirality)
    except (RuntimeError, ValueError):
        return None


def scaffold_groups(
    smiles: list[str], include_chirality: bool = True
) -> dict[str, list[int]]:
    """Bemis-Murcko scaffold -> the positions of ``smiles`` that share it.

    Groups are keyed in first-seen order; a SMILES without a scaffold (see
    :func:`murcko_scaffold`) is its own group.
    """
    scaffolds: dict[str, list[int]] = defaultdict(list)
    for i, smi in enumerate(smiles):
        scaffold = murcko_scaffold(smi, include_chirality=include_chirality)
        scaffolds[f"INVALID:{smi}" if scaffold is None else scaffold].append(i)
    return scaffolds


def deepchem_scaffold_split(
    smiles: list[str],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    include_chirality: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical DeepChem ScaffoldSplitter algorithm — deterministic.

    Fully determined by the SMILES list and the train/val ratios (no seed:
    multiple seeds only vary model init in the literature convention).
    ``include_chirality=True`` matches Uni-Mol's modern consensus.

    Algorithm: Bemis-Murcko scaffold per SMILES; group indices by scaffold;
    sort groups by (size, first-index) descending (the first-index tiebreaker
    reproduces DeepChem / Hu et al. exactly); greedily fill train, then valid,
    then test by the cutoffs.
    """
    scaffolds = scaffold_groups(smiles, include_chirality=include_chirality)
    scaffold_sets = sorted(
        scaffolds.values(), key=lambda x: (len(x), x[0]), reverse=True
    )
    n = len(smiles)
    train_cutoff = train_frac * n
    valid_cutoff = (train_frac + val_frac) * n

    train_idx: list[int] = []
    valid_idx: list[int] = []
    test_idx: list[int] = []
    for inds in scaffold_sets:
        if len(train_idx) + len(inds) > train_cutoff:
            if len(train_idx) + len(valid_idx) + len(inds) > valid_cutoff:
                test_idx.extend(inds)
            else:
                valid_idx.extend(inds)
        else:
            train_idx.extend(inds)

    return (
        np.sort(np.asarray(train_idx, dtype=int)),
        np.sort(np.asarray(valid_idx, dtype=int)),
        np.sort(np.asarray(test_idx, dtype=int)),
    )


def seeded_scaffold_train_valid_split(
    smiles: list[str],
    valid_fraction: float,
    seed: int,
    include_chirality: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded scaffold partition of ``smiles`` into train and valid.

    The chemprop "balanced" scaffold order: scaffold groups larger than half
    the valid target go first, then the rest, each part shuffled by ``seed``;
    groups fill train up to ``1 - valid_fraction`` of the rows and the rest go
    to valid. Putting the large groups first keeps one big scaffold from
    swallowing the valid fold. A scaffold group is never split.
    """
    if not 0.0 < valid_fraction < 1.0:
        raise ValueError(f"valid_fraction must be in (0, 1), got {valid_fraction}")
    groups = list(scaffold_groups(smiles, include_chirality=include_chirality).values())
    valid_target = valid_fraction * len(smiles)
    large = [group for group in groups if len(group) > valid_target / 2]
    small = [group for group in groups if len(group) <= valid_target / 2]
    generator = np.random.default_rng(seed)
    ordered = [large[i] for i in generator.permutation(len(large))] + [
        small[i] for i in generator.permutation(len(small))
    ]

    train_cutoff = (1.0 - valid_fraction) * len(smiles)
    train_idx: list[int] = []
    valid_idx: list[int] = []
    for group in ordered:
        if len(train_idx) + len(group) > train_cutoff:
            valid_idx.extend(group)
        else:
            train_idx.extend(group)
    return (
        np.sort(np.asarray(train_idx, dtype=int)),
        np.sort(np.asarray(valid_idx, dtype=int)),
    )


def fixed_test_seeded_split_columns(
    smiles: list[str],
    is_test: np.ndarray,
    seeds: list[int],
    valid_fraction: float,
    include_chirality: bool = True,
) -> dict[str, list[str]]:
    """Split columns with a fixed test fold and one seeded train/valid per seed.

    ``is_test`` marks the fixed test rows; every other row is partitioned by
    :func:`seeded_scaffold_train_valid_split` once per seed, with
    ``valid_fraction`` relative to the non-test rows. Returns
    ``{"split": …, "split__seed<s>": …}`` with ``split`` aliasing the first
    seed, each a ``train``/``valid``/``test`` value per row (§4.5).
    """
    is_test = np.asarray(is_test, dtype=bool)
    if is_test.shape != (len(smiles),):
        raise ValueError(f"is_test has shape {is_test.shape} for {len(smiles)} rows")
    if not is_test.any() or is_test.all():
        raise ValueError(
            f"the fixed test fold holds {int(is_test.sum())} of {len(smiles)} rows; "
            "it must be neither empty nor everything"
        )
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be non-empty and unique, got {seeds}")
    pool = np.flatnonzero(~is_test)
    pool_smiles = [smiles[position] for position in pool]
    columns: dict[str, list[str]] = {}
    for seed in seeds:
        values = np.full(len(smiles), "test", dtype=object)
        train_idx, valid_idx = seeded_scaffold_train_valid_split(
            pool_smiles, valid_fraction, seed, include_chirality=include_chirality
        )
        values[pool[train_idx]] = "train"
        values[pool[valid_idx]] = "valid"
        columns[f"split__seed{seed}"] = [str(value) for value in values]
    return {"split": list(columns[f"split__seed{seeds[0]}"]), **columns}


def random_split_columns(
    row_count: int,
    seeds: list[int],
    train_fraction: float = 0.8,
    valid_fraction: float = 0.1,
) -> dict[str, list[str]]:
    """Split columns of a seeded random partition, with a new test fold per seed.

    The MoleculeNet paper (Wu et al. 2018) recommends a random split for its
    regression sets, and the published baselines on ESOL, FreeSolv and
    Lipophilicity are reported under one, so a scaffold-split score cannot be
    compared with them. This splitter exists for that comparison only; a
    scaffold split is the harder and more honest test, because a random split
    puts molecules of the same scaffold in train and test.

    Unlike :func:`fixed_test_seeded_split_columns` the test fold is drawn anew
    for every seed, so no two columns share one. A score averaged over these
    columns therefore mixes split variance with seed variance, and a paired
    comparison against another arm cannot assume a shared test fold.

    Rows are drawn independently: this splitter keeps nothing together, so it
    suits a dataset whose rows are one molecule each (the MoleculeNet
    regression sets, where the preparer has already merged replicates). For
    rows that must stay in one fold, such as the stereoisomers of a molecule,
    use a grouped splitter instead (``packed_group_split`` of the QM9-OR
    source).

    Returns ``{"split__random_seed<s>": …}``, each a ``train``/``valid``/``test``
    value per row (§4.5). The bare ``split`` column is not written, so a
    dataset keeps whichever partition it already names as its default.

    Raises:
        ValueError: if ``row_count`` is too small to fill all three folds, the
            fractions do not leave a positive test share, or ``seeds`` is empty
            or holds a repeat.
    """
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be non-empty and unique, got {seeds}")
    if train_fraction <= 0.0 or valid_fraction <= 0.0:
        raise ValueError(
            f"train and valid fractions must be positive, got "
            f"{train_fraction} and {valid_fraction}"
        )
    test_fraction = 1.0 - train_fraction - valid_fraction
    if test_fraction <= 0.0:
        raise ValueError(
            f"train {train_fraction} and valid {valid_fraction} leave no test "
            "share; they must sum to less than 1"
        )
    valid_count = round(row_count * valid_fraction)
    test_count = round(row_count * test_fraction)
    if min(valid_count, test_count, row_count - valid_count - test_count) < 1:
        raise ValueError(
            f"{row_count} rows split {train_fraction}/{valid_fraction}/"
            f"{test_fraction:.4g} leave an empty fold"
        )
    columns: dict[str, list[str]] = {}
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(row_count)
        values = np.full(row_count, "train", dtype=object)
        values[order[:test_count]] = "test"
        values[order[test_count : test_count + valid_count]] = "valid"
        columns[f"split__random_seed{seed}"] = [str(value) for value in values]
    return columns


def random_split_notice(
    seeds: list[int], train_fraction: float, valid_fraction: float
) -> str:
    """The provenance notice for :func:`random_split_columns`."""
    test_fraction = 1.0 - train_fraction - valid_fraction
    return (
        "Random split columns (split__random_seed<seed>) for comparison with "
        "published MoleculeNet baselines, which follow the random-split "
        "recommendation of Wu et al. 2018 for the regression sets: rows are "
        f"shuffled per seed ({', '.join(str(seed) for seed in seeds)}) and cut "
        f"{train_fraction:.4g}/{valid_fraction:.4g}/{test_fraction:.4g} into "
        "train, valid and test. The test fold differs between these columns "
        "and from the scaffold test fold, so scores over them are not paired "
        "with any other split column's."
    )


def scaffold_test_mask(
    smiles: list[str],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    include_chirality: bool = True,
) -> np.ndarray:
    """The test part of :func:`deepchem_scaffold_split` as a boolean row mask."""
    _, _, test_idx = deepchem_scaffold_split(
        smiles, train_frac, val_frac, include_chirality=include_chirality
    )
    is_test = np.zeros(len(smiles), dtype=bool)
    is_test[test_idx] = True
    return is_test
