"""The general 2-TP pseudoscalar path finder (the engine built on it is tested in
``model/preprocessing/test_pseudoscalar_tp.py``).

Expected path sets were enumerated by hand from the selection rules (l-triangle,
parity, l>=1 intermediate, contraction to 0o) and independently cross-checked. Each
case asserts the EXACT set of paths, not just the count.
"""

import pytest

from remedi.utils.pseudoscalar_paths import find_pseudoscalar_paths

# (input irreps, exact expected set of path strings)
PATH_CASES = [
    # same-irrep case: the classic vector triple product, 1 path
    ("1o", {"1o ⊗ 1o → 1e ; 1e ⊗ 1o → 0o"}),
    # proper tensors up to l=2: 3 paths (incl. an l=2 path the old 1o code can't use)
    (
        "0e+1o+2e",
        {
            "1o ⊗ 1o → 1e ; 1e ⊗ 1o → 0o",
            "1o ⊗ 2e → 2o ; 2o ⊗ 2e → 0o",
            "2e ⊗ 2e → 1e ; 1e ⊗ 1o → 0o",
        },
    ),
    # no odd degree available: 0 paths
    ("0e+2e", set()),
    # two odd types: 6 paths
    (
        "1o+2o",
        {
            "1o ⊗ 1o → 1e ; 1e ⊗ 1o → 0o",
            "1o ⊗ 1o → 2e ; 2e ⊗ 2o → 0o",
            "1o ⊗ 2o → 1e ; 1e ⊗ 1o → 0o",
            "1o ⊗ 2o → 2e ; 2e ⊗ 2o → 0o",
            "2o ⊗ 2o → 1e ; 1e ⊗ 1o → 0o",
            "2o ⊗ 2o → 2e ; 2e ⊗ 2o → 0o",
        },
    ),
    # mixed parity: pseudoscalar + axial vector, 1 path
    ("0o+1e", {"0o ⊗ 1e → 1o ; 1o ⊗ 1e → 0o"}),
    # higher l_max: 8 paths
    (
        "1o+2e+3o",
        {
            "1o ⊗ 1o → 1e ; 1e ⊗ 1o → 0o",
            "1o ⊗ 2e → 2o ; 2o ⊗ 2e → 0o",
            "1o ⊗ 3o → 3e ; 3e ⊗ 3o → 0o",
            "2e ⊗ 2e → 1e ; 1e ⊗ 1o → 0o",
            "2e ⊗ 2e → 3e ; 3e ⊗ 3o → 0o",
            "2e ⊗ 3o → 2o ; 2o ⊗ 2e → 0o",
            "3o ⊗ 3o → 1e ; 1e ⊗ 1o → 0o",
            "3o ⊗ 3o → 3e ; 3e ⊗ 3o → 0o",
        },
    ),
]


PATH_IDS = [irreps for irreps, _ in PATH_CASES]


@pytest.mark.parametrize("irreps_str, expected", PATH_CASES, ids=PATH_IDS)
def test_find_pseudoscalar_paths(irreps_str, expected):
    found = {str(p) for p in find_pseudoscalar_paths(irreps_str)}
    assert found == expected
