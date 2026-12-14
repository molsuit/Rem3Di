"""Cluster choice and structure views of ``scripts/evaluation/plot_tmqm_cluster_figure.py``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.data import atomic_numbers

from testing import load_script_module

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "scripts"
    / "evaluation"
    / "plot_tmqm_cluster_figure.py"
)

D_BLOCK_ROWS = {
    "3d": ["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"],
    "4d": ["Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"],
    "5d": ["La", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"],
}


@pytest.fixture(scope="module")
def figure_script():
    return load_script_module(SCRIPT)


def _table(figure_script) -> pd.DataFrame:
    """Three clusters and some unassigned complexes.

    Cluster 0 (40 complexes) is 90 % carbonyl, cluster 1 (100 complexes) is 85 %
    carbonyl and all Fe, cluster 2 (60 complexes) is half carbonyl; 20 complexes
    have no cluster.
    """
    random = np.random.default_rng(0)
    cluster = np.repeat([0, 1, 2, -1], [40, 100, 60, 20])
    carbonyl = np.concatenate(
        [
            np.arange(40) < 36,
            np.arange(100) < 85,
            np.arange(60) < 30,
            np.zeros(20, dtype=bool),
        ]
    )
    metal = np.where(cluster == 1, "Fe", "Re")
    table = pd.DataFrame(
        {
            "metal": metal,
            "metal_atomic_number": [atomic_numbers[symbol] for symbol in metal],
            "atom_count": 30,
            "cluster": cluster,
            "umap_x": random.normal(size=len(cluster)) + 6.0 * cluster,
            "umap_y": random.normal(size=len(cluster)),
        }
    )
    for motif in figure_script.FIGURE_MOTIFS:
        table[motif.name] = False
    table["carbonyl"] = carbonyl
    table["metal_Fe"] = metal == "Fe"
    return table


def _complex(metal: str = "Fe") -> Atoms:
    """A chiral four-coordinate complex with one hydrogen."""
    return Atoms(
        symbols=[metal, "N", "O", "Cl", "C", "H"],
        positions=[
            (0.0, 0.0, 0.0),
            (1.2, 1.2, 1.2),
            (-1.2, -1.2, 1.2),
            (-1.3, 1.3, -1.3),
            (1.2, -1.2, -1.2),
            (1.9, -1.9, -1.2),
        ],
    )


def _handedness(positions: np.ndarray) -> float:
    """The signed volume spanned by the first three ligand atoms around the metal."""
    return float(np.linalg.det(positions[1:4] - positions[0]))


def test_every_periodic_group_holds_one_metal_of_each_row(figure_script) -> None:
    for row, metals in D_BLOCK_ROWS.items():
        numbers = [atomic_numbers[symbol] for symbol in metals]
        assert [figure_script.metal_row(number) for number in numbers] == [row] * 10
        assert [figure_script.periodic_group(number) for number in numbers] == list(
            range(3, 13)
        )


def test_an_element_outside_the_d_block_is_refused(figure_script) -> None:
    with pytest.raises(ValueError, match="not a 3d, 4d or 5d metal"):
        figure_script.metal_row(atomic_numbers["Ce"])


def test_a_motif_gets_the_largest_cluster_that_holds_it_purely(figure_script) -> None:
    table = _table(figure_script)

    chosen = figure_script.choose_clusters(
        table, minimum_share=0.8, maximum_example_atoms=45
    )

    by_motif = {item.motif.name: item for item in chosen}
    # Fe comes first in the motif order and takes cluster 1; carbonyl then gets
    # the largest cluster that is still free, not the purest one overall.
    assert by_motif["metal_Fe"].cluster == 1
    carbonyl = by_motif["carbonyl"]
    assert carbonyl.cluster == 0
    assert carbonyl.size == 40
    assert carbonyl.share == pytest.approx(0.9)
    assert carbonyl.qualifying_cluster_count == 2
    assert carbonyl.motif_coverage == pytest.approx(36 / 151)
    assert carbonyl.dataset_share == pytest.approx(151 / 220)
    assert carbonyl.metal_shares == {"Re": 1.0}
    assert set(by_motif) == {"metal_Fe", "carbonyl"}


def test_the_example_is_the_small_member_nearest_to_the_cluster_median(
    figure_script,
) -> None:
    table = _table(figure_script)
    members = table[(table.cluster == 0) & table.carbonyl]
    centre = table[table.cluster == 0][["umap_x", "umap_y"]].median()
    distance = np.hypot(members.umap_x - centre.umap_x, members.umap_y - centre.umap_y)
    nearest, second = distance.sort_values().index[:2]
    table.loc[nearest, "atom_count"] = 80

    chosen = figure_script.choose_clusters(
        table, minimum_share=0.8, maximum_example_atoms=45
    )

    carbonyl = next(item for item in chosen if item.motif.name == "carbonyl")
    assert carbonyl.example_row == second


def test_cluster_purity_is_the_share_of_the_most_common_metal(figure_script) -> None:
    table = _table(figure_script)
    table.loc[table.index[:10], "metal"] = "Tc"

    purity = figure_script.summarise_cluster_purity(table)

    assert purity.clusters.tolist() == [0, 1, 2]
    assert purity.sizes.tolist() == [40, 100, 60]
    assert purity.most_common_metal_share.tolist() == pytest.approx([0.75, 1.0, 1.0])
    assert purity.unassigned_share == pytest.approx(20 / 220)
    assert purity.dataset_most_common_metal == "Re"


def test_a_structure_is_only_rotated_never_mirrored(figure_script) -> None:
    molecule = _complex()

    drawing = figure_script.prepare_structure_drawing(molecule)

    assert drawing.symbols == ["Fe", "N", "O", "Cl", "C", "H"]
    assert drawing.metal_index == 0
    original_positions = molecule.get_positions()
    original = np.linalg.norm(
        original_positions[:, None] - original_positions[None, :], axis=2
    )
    drawn = np.linalg.norm(
        drawing.positions[:, None] - drawing.positions[None, :], axis=2
    )
    np.testing.assert_allclose(drawn, original, atol=1e-9)
    assert _handedness(drawing.positions) == pytest.approx(
        _handedness(original_positions)
    )
    assert (0, 1) in drawing.bonds
    assert (4, 5) in drawing.bonds


def test_a_structure_without_a_metal_is_refused(figure_script) -> None:
    with pytest.raises(ValueError, match="0 metal centres"):
        figure_script.prepare_structure_drawing(_complex()[1:])


def test_a_rendering_is_opaque_on_the_atoms_and_clear_around_them(
    figure_script,
) -> None:
    drawing = figure_script.prepare_structure_drawing(_complex())

    image = figure_script.render_structure(drawing, pixels_per_angstrom=20.0)

    rows, columns, channels = image.shape
    assert channels == 4
    assert columns == int(np.ceil(2 * drawing.half_extent[0] * 20.0))
    assert rows == int(np.ceil(2 * drawing.half_extent[1] * 20.0))
    assert image.min() >= 0.0
    assert image.max() <= 1.0
    metal = drawing.positions[drawing.metal_index]
    metal_row = int(rows / 2 - metal[1] * 20.0)
    metal_column = int(columns / 2 + metal[0] * 20.0)
    covered_by_another_atom = any(
        np.hypot(*(position[:2] - metal[:2])) < radius and position[2] > metal[2]
        for index, (position, radius) in enumerate(
            zip(drawing.positions, drawing.radii, strict=True)
        )
        if index != drawing.metal_index
    )
    assert image[metal_row, metal_column, 3] == pytest.approx(1.0)
    if not covered_by_another_atom:
        # The metal is lit: its colour is that of iron, not black and not white.
        assert 0.05 < image[metal_row, metal_column, :3].mean() < 0.95
    # Something of the image is empty, and the empty part is fully transparent.
    assert (image[..., 3] == 0).any()


def test_a_box_knows_what_crosses_it(figure_script) -> None:
    box = figure_script.Rectangle(left=10.0, bottom=10.0, width=20.0, height=10.0)

    assert box.crossed_by(np.array([0.0, 15.0]), np.array([40.0, 15.0]))
    assert not box.crossed_by(np.array([0.0, 25.0]), np.array([40.0, 25.0]))
    assert not box.crossed_by(np.array([0.0, 15.0]), np.array([5.0, 15.0]))
    np.testing.assert_allclose(box.entry_point(np.array([0.0, 15.0])), [10.0, 15.0])
    np.testing.assert_allclose(box.entry_point(np.array([20.0, 40.0])), [20.0, 20.0])
    assert box.overlaps(figure_script.Rectangle(25.0, 15.0, 20.0, 20.0))
    assert not box.overlaps(figure_script.Rectangle(31.0, 10.0, 5.0, 5.0))


def test_insets_cover_no_complex_and_do_not_collide(figure_script) -> None:
    random = np.random.default_rng(1)
    # A band of complexes through the middle of the panel and two clusters in it.
    points_x = random.uniform(70.0, 110.0, size=4000)
    points_y = random.uniform(5.0, 165.0, size=4000)
    outlines = [
        figure_script.ClusterOutline((90.0, 50.0), 8.0, 8.0, 0.0, 1.0),
        figure_script.ClusterOutline((90.0, 120.0), 8.0, 8.0, 0.0, 1.0),
    ]
    occupancy = figure_script.occupancy_table(points_x, points_y, outlines)

    placements = figure_script.arrange(
        [
            figure_script._inset_candidates(occupancy, (30.0, 25.0), outline, [other])
            for outline, other in zip(outlines, reversed(outlines), strict=True)
        ]
        + [figure_script._key_candidates(occupancy)]
    )

    assert len(placements) == 3
    for index, placement in enumerate(placements):
        box = placement.box
        inside = (
            (points_x > box.left)
            & (points_x < box.right)
            & (points_y > box.bottom)
            & (points_y < box.top)
        )
        assert not inside.any()
        assert box.left >= 0.0
        assert box.right <= figure_script.FIGURE_WIDTH
        assert not any(box.overlaps(other.box) for other in placements[index + 1 :])
    # Each inset sits beside the band at the height of its own cluster.
    assert abs(placements[0].leader_end[1] - 50.0) < 15.0
    assert abs(placements[1].leader_end[1] - 120.0) < 15.0


def test_an_ellipse_follows_the_long_axis_of_its_cluster(figure_script) -> None:
    random = np.random.default_rng(3)
    along = random.normal(scale=2.0, size=2000)
    across = random.normal(scale=0.4, size=2000)
    table = pd.DataFrame(
        {
            "cluster": 0,
            "umap_x": 5.0 + (along - across) / np.sqrt(2),
            "umap_y": 3.0 + (along + across) / np.sqrt(2),
        }
    )
    placement = figure_script.MapPlacement(millimetres_per_unit=4.0, origin=(0.0, 0.0))

    outline = figure_script.outline_cluster(table, 0, placement)

    assert outline.centre == pytest.approx((20.0, 12.0), abs=0.8)
    assert np.tan(outline.angle) == pytest.approx(1.0, abs=0.1)
    assert outline.width > 2.5 * outline.height
    assert outline.member_share_inside > 0.7
    assert outline.rim_distance(np.array([1.0, 1.0]) / np.sqrt(2)) == pytest.approx(
        outline.width / 2, rel=0.02
    )
    box = outline.bounding_box()
    assert box.width == pytest.approx(box.height, rel=0.05)
    assert box.width < outline.width


def test_insets_that_do_not_fit_are_reported(figure_script) -> None:
    random = np.random.default_rng(2)
    points_x = random.uniform(0.0, figure_script.FIGURE_WIDTH, size=20000)
    points_y = random.uniform(0.0, figure_script.FIGURE_HEIGHT, size=20000)
    outline = figure_script.ClusterOutline((90.0, 85.0), 8.0, 8.0, 0.0, 1.0)
    occupancy = figure_script.occupancy_table(points_x, points_y, [outline])

    with pytest.raises(ValueError, match="do not fit"):
        figure_script.arrange(
            [figure_script._inset_candidates(occupancy, (30.0, 25.0), outline, [])]
        )


def test_metals_of_a_row_share_a_hue_and_darken_along_the_groups(
    figure_script,
) -> None:
    for metals in D_BLOCK_ROWS.values():
        colours = np.array(
            [figure_script.metal_colour(atomic_numbers[symbol]) for symbol in metals]
        )
        lightness = colours.sum(axis=1)
        assert (np.diff(lightness) < 0).all()
    assert (
        len(
            {
                figure_script.metal_colour(atomic_numbers[symbol])
                for metals in D_BLOCK_ROWS.values()
                for symbol in metals
            }
        )
        == 30
    )


def test_the_figure_is_drawn_with_embedded_fonts(figure_script, tmp_path) -> None:
    table = _table(figure_script)
    chosen = figure_script.choose_clusters(
        table, minimum_share=0.8, maximum_example_atoms=45
    )
    purity = figure_script.summarise_cluster_purity(table)
    molecules = {
        item.example_row: _complex(table.metal[item.example_row]) for item in chosen
    }

    figure, outlines = figure_script.draw_figure(table, chosen, molecules, purity)
    figure.savefig(tmp_path / "figure.pdf")
    record = figure_script.build_record(
        table, chosen, outlines, molecules, purity, 0.8, 45
    )

    assert figure.get_size_inches()[0] == pytest.approx(180 / 25.4)
    assert len(figure.axes) == 1
    assert len(outlines) == len(chosen) == len(record.circled_clusters)
    assert all(0.0 < outline.member_share_inside <= 1.0 for outline in outlines)
    assert all(outline.width >= outline.height for outline in outlines)
    assert record.median_share_of_most_common_metal == pytest.approx(1.0)
    assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert (tmp_path / "figure.pdf").stat().st_size > 0
