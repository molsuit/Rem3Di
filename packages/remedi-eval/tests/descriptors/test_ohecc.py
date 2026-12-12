"""The OHECC descriptor of QM9-OR: the source's flattened ``xyz`` array per row."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from remedi_data.preparation.structures.sources.qm9or import RAW_FILE_NAME
from remedi_eval.descriptors.ohecc import (
    OheccDescriptorConfig,
    ohecc_matrix,
    write_ohecc_descriptor,
)


def test_a_row_is_its_source_array_and_a_mirror_row_has_x_negated() -> None:
    generator = np.random.default_rng(0)
    xyz_by_entry = generator.normal(size=(3, 27, 8))

    matrix = ohecc_matrix(
        xyz_by_entry,
        source_entry=np.array([2, 2, 0]),
        mirror_image=np.array([False, True, False]),
    )

    assert matrix.shape == (3, 216)
    np.testing.assert_allclose(matrix[0], xyz_by_entry[2].reshape(-1), rtol=1e-6)
    np.testing.assert_allclose(matrix[2], xyz_by_entry[0].reshape(-1), rtol=1e-6)
    mirrored = matrix[1].reshape(27, 8)
    np.testing.assert_allclose(mirrored[:, 0], -xyz_by_entry[2][:, 0], rtol=1e-6)
    np.testing.assert_allclose(mirrored[:, 1:], xyz_by_entry[2][:, 1:], rtol=1e-6)
    # The source array itself is left as it was.
    assert not np.shares_memory(matrix, xyz_by_entry)


def test_a_raw_file_that_is_not_the_pinned_one_is_not_loaded(tmp_path: Path) -> None:
    (tmp_path / RAW_FILE_NAME).write_bytes(b"not the pinned pickle")
    config = OheccDescriptorConfig(
        dataset=tmp_path / "qm9or",
        raw_directory=tmp_path,
        embeddings_root=tmp_path / "descriptors",
    )
    with pytest.raises(ValueError, match="not the pinned"):
        write_ohecc_descriptor(config)
