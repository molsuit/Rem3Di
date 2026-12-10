"""Identity columns: dense ids and the mirror-image relation
(``remedi_data.format.identity``)."""

from __future__ import annotations

import pandas as pd
import pytest
from rdkit import Chem

from remedi_data.format import (
    SmilesParseError,
    assign_identity,
    canonical_smiles_pair,
    identity_from_canonical,
    mirror_isomeric_smiles,
)
from testing import make_bundle, make_bundle_spec

L_ALANINE = "C[C@H](N)C(=O)O"
D_ALANINE = "C[C@@H](N)C(=O)O"

#: Found in PCQM4Mv2: RDKit keeps tags on the symmetric cage atoms of this
#: achiral molecule; writing the first spelling and parsing it again gives the
#: second, which is a fixed point and its own mirror image.
CAGE_SPELLING = "O=CCC[C@H]1[C@@H]2CC[C@H]1CC2"
CAGE_FIXED_POINT = "O=CCC[C@H]1[C@H]2CC[C@@H]1CC2"


def test_identity_assignment_of_the_six_rows() -> None:
    table = make_bundle().table
    # the alanine pair: one constitution, two stereoisomers, each the other's mirror
    assert table.loc[0, "molecule_id"] == table.loc[1, "molecule_id"]
    assert table.loc[0, "enantiomer_of"] == table.loc[1, "stereoisomer_id"]
    assert table.loc[1, "enantiomer_of"] == table.loc[0, "stereoisomer_id"]
    # achiral, meso, partner-less and achiral rows have no mirror partner
    assert table.loc[2:, "enantiomer_of"].isna().all()
    assert table["stereoisomer_id"].tolist() == list(range(6))


def test_identity_table_frame_is_the_fixed_columns_of_a_smiles_bundle() -> None:
    frame = assign_identity(["Oc1ccccc1", "c1ccccc1O", "CCO"]).to_frame()
    assert list(frame.columns) == make_bundle_spec().fixed_columns()
    # two spellings of phenol collapse onto one stereoisomer
    assert frame["stereoisomer_id"].tolist() == [0, 0, 1]
    assert str(frame["enantiomer_of"].dtype) == "Int64"


def test_meso_compound_has_no_enantiomer() -> None:
    meso = Chem.MolToSmiles(Chem.MolFromSmiles("O[C@@H]([C@@H](O)C(O)=O)C(O)=O"))
    assert mirror_isomeric_smiles(meso) == meso
    assert assign_identity([meso]).enantiomer_of.isna().all()


def test_two_stereocentres_pair_only_exact_mirror_images() -> None:
    frame = assign_identity(
        [
            "C[C@H](O)[C@H](C)N",
            "C[C@@H](O)[C@@H](C)N",
            "C[C@H](O)[C@@H](C)N",
            "C[C@@H](O)[C@H](C)N",
        ]
    ).to_frame()
    assert frame["molecule_id"].nunique() == 1
    assert frame["stereoisomer_id"].nunique() == 4
    assert frame.loc[0, "enantiomer_of"] == frame.loc[1, "stereoisomer_id"]
    assert frame.loc[2, "enantiomer_of"] == frame.loc[3, "stereoisomer_id"]


def test_identity_from_canonical_numbers_repeated_rows_like_their_first() -> None:
    """The structure preparers' path: canonical SMILES in, one row per conformer,
    so a stereoisomer repeats and every repeat carries its first row's ids."""
    rows = [L_ALANINE, D_ALANINE, "CC(N)C(=O)O", L_ALANINE, "CCO", D_ALANINE]
    canonical = [Chem.CanonSmiles(smiles) for smiles in rows]
    identity = identity_from_canonical(
        canonical,
        [Chem.CanonSmiles(smiles, useChiral=False) for smiles in rows],
        [mirror_isomeric_smiles(smiles) for smiles in canonical],
    )
    assert identity.stereoisomer_id.tolist() == [0, 1, 2, 0, 3, 1]
    assert identity.molecule_id.tolist() == [0, 0, 0, 0, 1, 0]
    assert identity.enantiomer_of.tolist() == [1, 0, pd.NA, 1, pd.NA, 0]


def test_a_one_sided_mirror_relation_is_not_a_pair() -> None:
    assert mirror_isomeric_smiles(CAGE_SPELLING) == CAGE_FIXED_POINT
    assert mirror_isomeric_smiles(CAGE_FIXED_POINT) == CAGE_FIXED_POINT
    smiles = [CAGE_SPELLING, CAGE_FIXED_POINT, L_ALANINE, D_ALANINE]
    canonical_alanines = [Chem.CanonSmiles(value) for value in smiles[2:]]
    identity = identity_from_canonical(
        [*smiles[:2], *canonical_alanines],
        ["O=CCCC1C2CCC1CC2"] * 2 + ["CC(N)C(=O)O"] * 2,
        [mirror_isomeric_smiles(value) for value in [*smiles[:2], *canonical_alanines]],
    )
    assert identity.enantiomer_of.tolist() == [pd.NA, pd.NA, 3, 2]


@pytest.mark.parametrize(
    "canonicalise",
    [
        canonical_smiles_pair,
        mirror_isomeric_smiles,
        lambda text: assign_identity([text]),
    ],
    ids=["canonical_smiles_pair", "mirror_isomeric_smiles", "assign_identity"],
)
def test_an_unparsable_smiles_is_a_parse_error(canonicalise) -> None:
    with pytest.raises(SmilesParseError, match="C1CC"):
        canonicalise("C1CC")
