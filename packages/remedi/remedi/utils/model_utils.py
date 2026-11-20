from collections.abc import Iterable

from e3nn.o3 import Irreps


def irreps_from_text(text: str) -> Irreps:
    """e3nn irreps of a string such as ``"128x0e+128x1o"``."""
    irreps = Irreps(text)
    if not isinstance(irreps, Irreps):  # e3nn types its constructor as a union
        raise TypeError(f"{text!r} is not irreps")
    return irreps


def concatenate_irreps(irreps: Iterable[Irreps]) -> Irreps:
    """The irreps of the concatenated features (blocks kept in order, not merged)."""
    return irreps_from_text("+".join(str(block) for block in irreps if len(block)))


def get_invariant_indices(irreps: Irreps) -> tuple[list[int], Irreps]:
    """
    Gets the slices for all irreps indices, and only returns those with degree 0
    """
    total_dim = irreps.dim
    slices = irreps.slices()
    invariant_slices = []
    out_irrep = []
    for idx, irrep_slice in enumerate(irreps):
        if irrep_slice.ir[0] == 0:
            out_irrep.append(irrep_slice)
            invariant_slices.append(slices[idx])

    index_list = slices_to_index_list(
        slices=invariant_slices, sequence_length=total_dim
    )
    return index_list, irreps_from_text("+".join(str(block) for block in out_irrep))


def get_equivariant_irreps(irreps: Irreps):
    irreps = irreps_from_text(str(irreps))  # normalise input
    filtered = [
        (mul, ir)
        for mul, ir in irreps  # keep l>0
        if ir.l > 0
    ]
    return Irreps(filtered)


def get_pseudoscalar_indices(irreps: Irreps):
    all_slices = irreps.slices()

    # Zip together blocks and their slices so we can filter in one pass
    pseudoscalar_slices = [
        sl
        for (mul, ir), sl in zip(irreps, all_slices, strict=False)
        if ir.l == 0 and ir.p == -1  # l == 0  ➜ scalar,  p == -1 ➜ odd
    ]

    return pseudoscalar_slices


def slices_to_index_list(slices, sequence_length):
    # Using a list comprehension to flatten the list of indices
    return [i for s in slices for i in range(*s.indices(sequence_length))]


def get_pseudoscalars_indices(irreps: Irreps):
    """
    Gets the slices for all irreps indices, and only returns those with degree 0 and odd parity
    """
    total_dim = irreps.dim
    slices = irreps.slices()
    invariant_slices = []
    out_irrep = []

    for idx, irrep_slice in enumerate(irreps):
        # print(irrep_slice.ir)
        if irrep_slice.ir[0] == 0 and irrep_slice.ir[-1] == -1:
            out_irrep.append(irrep_slice)
            invariant_slices.append(slices[idx])

    index_list = slices_to_index_list(
        slices=invariant_slices, sequence_length=total_dim
    )
    return index_list, Irreps(out_irrep)
