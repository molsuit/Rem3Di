"""The transition-metal figure of the paper from one tmQM descriptor analysis run.

Reads the chemiscope export of a descriptor analysis run on tmQM (the 2D UMAP
and the HDBSCAN cluster of every complex) and draws one panel, about as wide as
the text block (180 mm): the UMAP coloured by the metal centre (one hue per row
of the d block, one shade per periodic group; complexes without a cluster in
grey). For each ligand motif of the figure the largest cluster in which the motif
reaches ``--minimum-share`` is circled and one of its complexes is rendered next
to it. The label gives the share of the cluster that has the motif and the size
of the cluster, so that an inset is a measured statement about its cluster, not
an example picked by eye.

Nothing in the figure is chosen by hand: the cluster of a motif, the complex that
is drawn (the member with the motif nearest to the cluster's median map position,
among those with at most ``--maximum-example-atoms`` atoms), the direction a
structure is viewed from (the one in which the atoms hide each other least) and
the place of an inset (free of complexes, as near to its cluster as possible) all
follow from the rules in this file.

    uv run --no-sync python scripts/evaluation/plot_tmqm_cluster_figure.py \
        --run /dais/fs/scratch/wedigs/remedi/eval_runs/descriptor_analysis/tmqm_tmqm_and_benchmark_conformers

Writes ``tmqm_cluster_figure.{pdf,png}``, ``tmqm_cluster_figure.yaml`` (the chosen
clusters and the numbers a caption needs) and ``structure_motifs.parquet`` (the
motif flags of every complex, reused by the next call) into the run's output
directory (its ``output_root``; runs made before 2026-12-12, inside the eval
manifest, keep it in ``<run>/descriptor_analysis``).
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import logging
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from ase.data.colors import jmol_colors
from ase.neighborlist import natural_cutoffs, neighbor_list
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.patches import Rectangle as RectanglePatch
from pydantic import BaseModel

from remedi_data.chemistry.tmqm_chemical_features import (
    compute_metal_environment_features,
)
from remedi_data.dataset import Dataset
from remedi_eval.descriptor_analysis.traits import (
    MOTIFS,
    Motif,
    metal_centre,
)

logger = logging.getLogger(__name__)

CHEMISCOPE_FILE = "chemiscope_clusters.json.gz"
MOTIF_TABLE_FILE = "structure_motifs.parquet"
FIGURE_STEM = "tmqm_cluster_figure"

#: The motifs of the figure, in the order they claim a cluster.
FIGURE_MOTIFS: list[Motif] = [
    MOTIFS["oxygen_donor"],
    MOTIFS["diimine_square_planar"],
    MOTIFS["diimine_octahedral"],
    metal_centre("Ti"),
    MOTIFS["sandwich"],
    metal_centre("Fe"),
    MOTIFS["phosphine"],
    MOTIFS["carborane"],
    MOTIFS["cyclopentadienyl_half_sandwich"],
    MOTIFS["arene_half_sandwich"],
    MOTIFS["carbonyl"],
]

# --- Typography and colour -------------------------------------------------------

#: The Helvetica clone of the manuscript, and what is used if it is not installed.
FONT_FAMILY = "TeX Gyre Heros"
FONT_FILE_STEM = "texgyreheros"
FALLBACK_FONT_FAMILY = "DejaVu Sans"
LABEL_FONT_SIZE = 9.0
FONT_SIZE = 7.5
INK = "black"
#: Complexes HDBSCAN leaves without a cluster.
UNASSIGNED_COLOUR = "#d9d9d9"
#: The colours of the manuscript: one matplotlib colour map per row of the d
#: block, from which the periodic groups 3 to 12 take shades from light to dark
#: (the two numbers are the part of the map that is used). The greens are kept
#: light and the reds dark, so that readers with red-green deficiency can tell
#: the two rows apart by lightness, and no ramp starts so pale that it could be
#: taken for the grey of the complexes without a cluster.
ROW_COLOUR_RAMPS: dict[str, tuple[str, float, float]] = {
    "3d": ("Greens", 0.38, 0.66),
    "4d": ("Blues", 0.45, 0.9),
    "5d": ("Reds", 0.68, 1.0),
}

# --- Layout, in millimetres ------------------------------------------------------

MILLIMETRES_PER_INCH = 25.4
FIGURE_WIDTH = 180.0
FIGURE_HEIGHT = 170.0
FIGURE_MARGIN = 1.5
#: Free space around the map, so that an ellipse at its rim stays in the panel.
MAP_MARGIN = 4.5
RASTER_DOTS_PER_INCH = 600
SCATTER_MARKER_AREA = 2.0
ELLIPSE_MINIMUM_DIAMETER = 5.0
ELLIPSE_MAXIMUM_DIAMETER = 22.0
#: The ellipse of a cluster is fitted to this share of its members (those
#: nearest to its median position) and spans this many standard deviations of
#: them to either side.
ELLIPSE_CORE_SHARE = 0.85
ELLIPSE_STANDARD_DEVIATIONS = 2.4
#: Resolution of the grid on which free space for the insets is searched.
PLACEMENT_CELL = 0.5
#: Free space kept around an inset, and between an inset and the nearest complex.
PLACEMENT_CLEARANCE = 1.0
MINIMUM_LEADER_LENGTH = 4.0
PLACEMENT_ORDER_COUNT = 600
#: A millimetre of leader over complexes costs as much as this many over free space.
LEADER_OVER_COMPLEXES_WEIGHT = 3.0
KEY_CELL_WIDTH = 4.8
KEY_CELL_HEIGHT = 4.0

# --- Structure insets ------------------------------------------------------------

STRUCTURE_MILLIMETRES_PER_ANGSTROM = 2.3
BALL_RADIUS_FACTOR = 0.5
METAL_BALL_RADIUS_FACTOR = 0.6
#: Hydrogens are drawn small, on thin sticks, so that they recede.
HYDROGEN_BALL_RADIUS = 0.15
BOND_RADIUS = 0.12
HYDROGEN_BOND_RADIUS = 0.07
BOND_CUTOFF_FACTOR = 1.1
VIEW_DIRECTION_COUNT = 400
#: Balls are this much larger when the view direction is scored, so that atoms
#: that merely come close in the projection also count as hiding each other.
VIEW_SCORING_RADIUS_FACTOR = 1.8
#: What it costs to hide an atom when the view direction is chosen: the metal
#: and the atoms bonded to it count most, hydrogens least. Two atoms that hide
#: each other cost the product of their weights.
METAL_VIEW_WEIGHT = 5.0
DONOR_VIEW_WEIGHT = 2.5
HEAVY_ATOM_VIEW_WEIGHT = 1.0
HYDROGEN_VIEW_WEIGHT = 0.15
#: The rendering is computed on a grid this many times finer than the 600 dpi
#: image it is averaged down to.
RENDER_SUPERSAMPLING = 3
LIGHT_DIRECTION = (-0.45, 0.55, 0.70)
AMBIENT_LIGHT = 0.38
SPECULAR_STRENGTH = 0.45
SPECULAR_EXPONENT = 45.0


def is_d_block_metal(atomic_number: int) -> bool:
    """Whether an element is one of the 30 metals of groups 3 to 12 (La for 5d)."""
    return (
        21 <= atomic_number <= 30
        or 39 <= atomic_number <= 48
        or atomic_number == 57
        or 72 <= atomic_number <= 80
    )


def metal_in(row: str, group: int) -> int:
    """The atomic number of the metal in a row (3d, 4d, 5d) and periodic group."""
    if row == "5d" and group == 3:
        return 57
    return {"3d": 18, "4d": 36, "5d": 68}[row] + group


def metal_row(atomic_number: int) -> str:
    """The row of the d block a metal belongs to; lanthanum counts as 5d.

    Raises:
        ValueError: for an element outside groups 3 to 12 of the three rows.
    """
    if 21 <= atomic_number <= 30:
        return "3d"
    if 39 <= atomic_number <= 48:
        return "4d"
    if atomic_number == 57 or 72 <= atomic_number <= 80:
        return "5d"
    raise ValueError(f"atomic number {atomic_number} is not a 3d, 4d or 5d metal")


def periodic_group(atomic_number: int) -> int:
    """The periodic group (3 to 12) of a 3d, 4d or 5d metal.

    Raises:
        ValueError: for an element outside groups 3 to 12 of the three rows.
    """
    row = metal_row(atomic_number)
    if atomic_number == 57:
        return 3
    return atomic_number - {"3d": 18, "4d": 36, "5d": 68}[row]


def build_motif_table(
    run_directory: Path, dataset_path: Path, cluster_size: int
) -> pd.DataFrame:
    """One row per tmQM complex: UMAP position, cluster and the motif flags.

    Raises:
        FileNotFoundError: if the run has no chemiscope export.
        KeyError: if the export has no clustering at ``cluster_size``.
        ValueError: if the export and the dataset do not hold the same complexes.
    """
    export = run_directory / CHEMISCOPE_FILE
    if not export.is_file():
        raise FileNotFoundError(
            f"{export} is missing: run a chemiscope_cluster task first"
        )
    with gzip.open(export, "rt") as handle:
        properties = json.load(handle)["properties"]
    cluster_key = f"cluster_mcs{cluster_size}"
    if cluster_key not in properties:
        raise KeyError(f"{export} has no {cluster_key}; it has {sorted(properties)}")

    dataset = Dataset.open(dataset_path)
    molecules = dataset.read_structures(np.arange(len(dataset))).to_atoms()
    if len(molecules) != len(properties[cluster_key]["values"]):
        raise ValueError(
            f"{export} describes {len(properties[cluster_key]['values'])} structures, "
            f"{dataset_path} holds {len(molecules)}"
        )
    features = compute_metal_environment_features(molecules)
    table = pd.DataFrame(
        {
            "metal": [record.metal_symbol for record in features],
            "metal_atomic_number": [
                atomic_numbers.get(record.metal_symbol, 0) for record in features
            ],
            "atom_count": [record.n_atoms for record in features],
        }
    )
    for motif in FIGURE_MOTIFS:
        table[motif.name] = [motif.present(record) for record in features]
    table["cluster"] = np.asarray(properties[cluster_key]["values"], dtype=np.int64)
    table["umap_x"] = np.asarray(properties["UMAP[1]"]["values"], dtype=np.float64)
    table["umap_y"] = np.asarray(properties["UMAP[2]"]["values"], dtype=np.float64)
    return table


# --- Which clusters the figure shows ---------------------------------------------


@dataclass(frozen=True)
class ChosenCluster:
    """The cluster that stands for one motif, with the numbers its label states."""

    motif: Motif
    cluster: int
    size: int
    share: float
    """Share of the cluster's complexes that have the motif."""
    dataset_share: float
    """Share of all complexes that have the motif."""
    motif_coverage: float
    """Share of all complexes with the motif that are in this cluster."""
    qualifying_cluster_count: int
    """Clusters in which the motif reaches the minimum share (this one included)."""
    metal_shares: dict[str, float]
    """The three most common metals of the cluster and their shares."""
    example_row: int


def choose_clusters(
    table: pd.DataFrame, minimum_share: float, maximum_example_atoms: int
) -> list[ChosenCluster]:
    """For every motif the largest unused cluster in which its share reaches ``minimum_share``.

    The complex that is drawn is the member with the motif that lies nearest to the
    cluster's median position in the map, among the members with at most
    ``maximum_example_atoms`` atoms (among all members with the motif if none is
    that small). A motif no cluster holds that purely is left out (and logged with
    its best share).
    """
    clustered = table[table.cluster >= 0]
    sizes = clustered.groupby("cluster").size()
    chosen: list[ChosenCluster] = []
    used: set[int] = set()
    for motif in FIGURE_MOTIFS:
        has_motif = table[motif.name]
        shares = has_motif[clustered.index].groupby(clustered.cluster).mean()
        qualifying = shares[shares >= minimum_share]
        candidates = qualifying[~qualifying.index.isin(used)]
        if candidates.empty:
            logger.warning(
                "%s: no unused cluster reaches a share of %.2f (best %.2f)",
                motif.label.replace("\n", " "),
                minimum_share,
                float(shares.max()),
            )
            continue
        cluster = int(sizes[candidates.index].idxmax())
        used.add(cluster)
        members = clustered[clustered.cluster == cluster]
        with_motif = members[has_motif[members.index]]
        small = with_motif[with_motif.atom_count <= maximum_example_atoms]
        pool = small if not small.empty else with_motif
        centre = members[["umap_x", "umap_y"]].median()
        distance = np.hypot(pool.umap_x - centre.umap_x, pool.umap_y - centre.umap_y)
        metal_counts = members.metal.value_counts(normalize=True).head(3)
        chosen.append(
            ChosenCluster(
                motif=motif,
                cluster=cluster,
                size=len(members),
                share=float(shares[cluster]),
                dataset_share=float(has_motif.mean()),
                motif_coverage=float(len(with_motif) / has_motif.sum()),
                qualifying_cluster_count=len(qualifying),
                metal_shares={
                    str(metal): float(share) for metal, share in metal_counts.items()
                },
                example_row=int(distance.idxmin()),
            )
        )
    return chosen


@dataclass(frozen=True)
class ClusterPurity:
    """How uniform the metal is within each cluster (panel c)."""

    clusters: np.ndarray
    sizes: np.ndarray
    most_common_metal_share: np.ndarray
    unassigned_share: float
    """Share of all complexes HDBSCAN leaves without a cluster."""
    dataset_most_common_metal: str
    dataset_most_common_metal_share: float


def summarise_cluster_purity(table: pd.DataFrame) -> ClusterPurity:
    """The share of the most common metal in every cluster.

    Raises:
        ValueError: if no complex is assigned to a cluster.
    """
    clustered = table[table.cluster >= 0]
    if clustered.empty:
        raise ValueError("no complex is assigned to a cluster")
    grouped = clustered.groupby("cluster").metal
    most_common = grouped.agg(
        lambda metals: metals.value_counts(normalize=True).iloc[0]
    )
    dataset_shares = table.metal.value_counts(normalize=True)
    return ClusterPurity(
        clusters=most_common.index.to_numpy(),
        sizes=grouped.size().to_numpy(),
        most_common_metal_share=most_common.to_numpy(dtype=np.float64),
        unassigned_share=float((table.cluster < 0).mean()),
        dataset_most_common_metal=str(dataset_shares.index[0]),
        dataset_most_common_metal_share=float(dataset_shares.iloc[0]),
    )


# --- Structure insets ------------------------------------------------------------


@dataclass(frozen=True)
class StructureDrawing:
    """A complex rotated into the view it is rendered in.

    ``positions`` are in ångström: first column to the right, second up, third
    towards the viewer, origin at the centre of the drawn extent.
    """

    symbols: list[str]
    positions: np.ndarray
    radii: np.ndarray
    colours: np.ndarray
    bonds: list[tuple[int, int]]
    metal_index: int

    @property
    def half_extent(self) -> np.ndarray:
        """Half the width and half the height of the drawing, ball radii included."""
        reach = np.abs(self.positions[:, :2]) + self.radii[:, None]
        return reach.max(axis=0)


def _view_directions(count: int) -> np.ndarray:
    """``count`` directions spread evenly over the sphere (a Fibonacci lattice)."""
    index = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * index / count)
    azimuth = np.pi * (1 + 5**0.5) * index
    return np.column_stack(
        [
            np.cos(azimuth) * np.sin(polar),
            np.sin(azimuth) * np.sin(polar),
            np.cos(polar),
        ]
    )


def _view_basis(direction: np.ndarray) -> np.ndarray:
    """A right-handed basis (right, up, towards the viewer) for a view direction."""
    helper = np.array([1.0, 0.0, 0.0])
    if abs(direction[0]) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    right = np.cross(helper, direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    return np.stack([right, up, direction])


def _hidden_length(
    projected: np.ndarray, radii: np.ndarray, weights: np.ndarray
) -> float:
    """How much the discs of the atoms overlap in a projection, weighted per pair."""
    separation = np.linalg.norm(projected[:, None, :] - projected[None, :, :], axis=2)
    overlap = np.clip(radii[:, None] + radii[None, :] - separation, 0.0, None)
    return float(np.triu(overlap * weights, k=1).sum())


def prepare_structure_drawing(molecule: Atoms) -> StructureDrawing:
    """Rotate a complex into the view it is rendered in.

    The view direction is the one of ``VIEW_DIRECTION_COUNT`` evenly spread
    directions in which the atoms hide each other least; hiding the metal or an
    atom bonded to it costs most, hiding a hydrogen least. Within the plane the complex is turned so
    that its longest extent is horizontal and the metal is in the upper half. Only
    rotations are applied, so the handedness of the complex is kept.

    Raises:
        ValueError: if the complex does not have exactly one 3d, 4d or 5d metal.
    """
    numbers = molecule.get_atomic_numbers()
    metals = [
        index for index, number in enumerate(numbers) if is_d_block_metal(int(number))
    ]
    if len(metals) != 1:
        raise ValueError(
            f"{molecule.get_chemical_formula()} has {len(metals)} metal centres, not one"
        )
    metal_index = metals[0]
    radii = BALL_RADIUS_FACTOR * covalent_radii[numbers]
    radii[numbers == 1] = HYDROGEN_BALL_RADIUS
    radii[metal_index] = METAL_BALL_RADIUS_FACTOR * covalent_radii[numbers[metal_index]]
    first, second = neighbor_list(
        "ij", molecule, natural_cutoffs(molecule, mult=BOND_CUTOFF_FACTOR)
    )
    bonds = [
        (int(start), int(end))
        for start, end in zip(first, second, strict=True)
        if start < end
    ]

    positions = molecule.get_positions() - molecule.get_positions().mean(axis=0)
    atom_weights = np.where(numbers == 1, HYDROGEN_VIEW_WEIGHT, HEAVY_ATOM_VIEW_WEIGHT)
    for start, end in bonds:
        if metal_index in (start, end):
            atom_weights[start if end == metal_index else end] = DONOR_VIEW_WEIGHT
    atom_weights[metal_index] = METAL_VIEW_WEIGHT
    weights = atom_weights[:, None] * atom_weights[None, :]
    scoring_radii = VIEW_SCORING_RADIUS_FACTOR * radii
    best_basis = _view_basis(np.array([0.0, 0.0, 1.0]))
    best_hidden = np.inf
    for direction in _view_directions(VIEW_DIRECTION_COUNT):
        basis = _view_basis(direction)
        hidden = _hidden_length((positions @ basis.T)[:, :2], scoring_radii, weights)
        if hidden < best_hidden - 1e-9:
            best_hidden, best_basis = hidden, basis
    rotated = positions @ best_basis.T

    # Turn within the plane: longest extent horizontal, metal in the upper half.
    _, principal_axes = np.linalg.eigh(np.cov(rotated[:, :2].T))
    major = principal_axes[:, -1]
    angle = -np.arctan2(major[1], major[0])
    if (rotated[metal_index, :2] @ np.array([-np.sin(-angle), np.cos(-angle)])) < 0:
        angle += np.pi
    cosine, sine = np.cos(angle), np.sin(angle)
    in_plane = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    rotated = rotated @ in_plane.T

    low = (rotated[:, :2] - radii[:, None]).min(axis=0)
    high = (rotated[:, :2] + radii[:, None]).max(axis=0)
    rotated[:, :2] -= (low + high) / 2
    return StructureDrawing(
        symbols=[chemical_symbols[number] for number in numbers],
        positions=rotated,
        radii=radii,
        colours=np.asarray(jmol_colors[numbers], dtype=np.float64),
        bonds=bonds,
        metal_index=metal_index,
    )


@dataclass
class _Canvas:
    """The buffers of a rendering: what is nearest to the viewer in every pixel."""

    horizontal: np.ndarray
    vertical: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    colour: np.ndarray

    def window(
        self, low: tuple[float, float], high: tuple[float, float]
    ) -> tuple[slice, slice]:
        """The rows and columns that cover a box given in ångström."""
        step = self.horizontal[1] - self.horizontal[0]
        columns = slice(
            max(int(np.floor((low[0] - self.horizontal[0]) / step)), 0),
            max(int(np.ceil((high[0] - self.horizontal[0]) / step)) + 1, 0),
        )
        rows = slice(
            max(int(np.floor((self.vertical[0] - high[1]) / step)), 0),
            max(int(np.ceil((self.vertical[0] - low[1]) / step)) + 1, 0),
        )
        return rows, columns

    def paint(
        self,
        window: tuple[slice, slice],
        covered: np.ndarray,
        depth: np.ndarray,
        normal: np.ndarray,
        colour: np.ndarray,
    ) -> None:
        """Keep a surface wherever it is nearer to the viewer than what is there."""
        nearer = covered & (depth > self.depth[window])
        self.depth[window][nearer] = depth[nearer]
        self.normal[window][nearer] = normal[nearer]
        self.colour[window][nearer] = colour


def _paint_ball(
    canvas: _Canvas, centre: np.ndarray, radius: float, colour: np.ndarray
) -> None:
    window = canvas.window(
        (centre[0] - radius, centre[1] - radius),
        (centre[0] + radius, centre[1] + radius),
    )
    offset_x = canvas.horizontal[window[1]][None, :] - centre[0]
    offset_y = canvas.vertical[window[0]][:, None] - centre[1]
    height_squared = radius**2 - offset_x**2 - offset_y**2
    covered = height_squared > 0
    height = np.sqrt(np.clip(height_squared, 0.0, None))
    normal = np.stack(
        [
            np.broadcast_to(offset_x, height.shape),
            np.broadcast_to(offset_y, height.shape),
            height,
        ],
        axis=-1,
    )
    canvas.paint(window, covered, centre[2] + height, normal / radius, colour)


def _paint_stick(
    canvas: _Canvas,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    colour: np.ndarray,
) -> None:
    """A cylinder from ``start`` to ``end``, seen along the third axis."""
    length = float(np.linalg.norm(end - start))
    if length < 1e-9:
        return
    axis = (end - start) / length
    # The view ray runs along the third axis; this is its part across the stick.
    across = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
    across_squared = float(across @ across)
    if across_squared < 1e-6:
        return  # seen end-on: hidden by the balls at its ends
    low = np.minimum(start, end)[:2] - radius
    high = np.maximum(start, end)[:2] + radius
    window = canvas.window((low[0], low[1]), (high[0], high[1]))
    offset_x = canvas.horizontal[window[1]][None, :] - start[0]
    offset_y = canvas.vertical[window[0]][:, None] - start[1]
    along_at_zero = offset_x * axis[0] + offset_y * axis[1] - start[2] * axis[2]
    radial = np.stack(
        [
            offset_x - along_at_zero * axis[0],
            offset_y - along_at_zero * axis[1],
            -start[2] - along_at_zero * axis[2],
        ],
        axis=-1,
    )
    linear = radial @ across
    discriminant = linear**2 - across_squared * ((radial**2).sum(axis=-1) - radius**2)
    covered = discriminant >= 0
    depth = (-linear + np.sqrt(np.clip(discriminant, 0.0, None))) / across_squared
    along = along_at_zero + depth * axis[2]
    covered &= (along >= 0) & (along <= length)
    normal = (radial + depth[..., None] * across) / radius
    canvas.paint(window, covered, depth, normal, colour)


def render_structure(
    drawing: StructureDrawing, pixels_per_angstrom: float
) -> np.ndarray:
    """A shaded ball-and-stick image of a complex: rows, columns, RGBA in [0, 1].

    Balls and sticks are intersected with one view ray per pixel (parallel
    projection), the nearest surface is lit from the upper left with a highlight,
    and the result is averaged down from a ``RENDER_SUPERSAMPLING`` times finer
    grid. A stick takes the colour of the atom at each of its ends.
    """
    fine = pixels_per_angstrom * RENDER_SUPERSAMPLING
    half_width, half_height = drawing.half_extent
    columns = int(np.ceil(2 * half_width * pixels_per_angstrom)) * RENDER_SUPERSAMPLING
    rows = int(np.ceil(2 * half_height * pixels_per_angstrom)) * RENDER_SUPERSAMPLING
    canvas = _Canvas(
        horizontal=(np.arange(columns) + 0.5 - columns / 2) / fine,
        vertical=(rows / 2 - np.arange(rows) - 0.5) / fine,
        depth=np.full((rows, columns), -np.inf),
        normal=np.zeros((rows, columns, 3)),
        colour=np.zeros((rows, columns, 3)),
    )
    for start, end in drawing.bonds:
        middle = (drawing.positions[start] + drawing.positions[end]) / 2
        to_hydrogen = "H" in (drawing.symbols[start], drawing.symbols[end])
        radius = HYDROGEN_BOND_RADIUS if to_hydrogen else BOND_RADIUS
        for atom in (start, end):
            _paint_stick(
                canvas, drawing.positions[atom], middle, radius, drawing.colours[atom]
            )
    for index in range(len(drawing.symbols)):
        _paint_ball(
            canvas,
            drawing.positions[index],
            float(drawing.radii[index]),
            drawing.colours[index],
        )

    light = np.asarray(LIGHT_DIRECTION) / np.linalg.norm(LIGHT_DIRECTION)
    halfway = light + np.array([0.0, 0.0, 1.0])
    halfway /= np.linalg.norm(halfway)
    diffuse = np.clip(canvas.normal @ light, 0.0, None)
    highlight = np.clip(canvas.normal @ halfway, 0.0, None) ** SPECULAR_EXPONENT
    # Surfaces that turn away from the viewer darken, which outlines every ball.
    facing = 0.55 + 0.45 * np.clip(canvas.normal[..., 2], 0.0, None)
    shaded = (
        canvas.colour
        * ((AMBIENT_LIGHT + (1 - AMBIENT_LIGHT) * diffuse) * facing)[..., None]
        + SPECULAR_STRENGTH * highlight[..., None]
    )
    opaque = np.isfinite(canvas.depth).astype(np.float64)

    def averaged(values: np.ndarray) -> np.ndarray:
        blocks = values.reshape(
            rows // RENDER_SUPERSAMPLING,
            RENDER_SUPERSAMPLING,
            columns // RENDER_SUPERSAMPLING,
            RENDER_SUPERSAMPLING,
            -1,
        )
        return blocks.mean(axis=(1, 3))

    coverage = averaged(opaque[..., None])
    colour = averaged(np.clip(shaded, 0.0, 1.0) * opaque[..., None]) / np.clip(
        coverage, 1e-9, None
    )
    return np.concatenate([colour, coverage], axis=-1)


# --- Geometry of the panel -------------------------------------------------------


@dataclass(frozen=True)
class Rectangle:
    """An axis-aligned box in millimetres from the lower left corner of the figure."""

    left: float
    bottom: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def top(self) -> float:
        return self.bottom + self.height

    def expanded(self, margin: float) -> Rectangle:
        return Rectangle(
            self.left - margin,
            self.bottom - margin,
            self.width + 2 * margin,
            self.height + 2 * margin,
        )

    def overlaps(self, other: Rectangle) -> bool:
        return (
            self.left < other.right
            and other.left < self.right
            and self.bottom < other.top
            and other.bottom < self.top
        )

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.left + self.width / 2, self.bottom + self.height / 2])

    def entry_point(self, point: np.ndarray) -> np.ndarray:
        """Where the straight line from an outside ``point`` to the centre enters."""
        offset = point - self.centre
        shrink = max(
            abs(offset[0]) / (self.width / 2), abs(offset[1]) / (self.height / 2), 1.0
        )
        return self.centre + offset / shrink

    def crossed_by(self, start: np.ndarray, end: np.ndarray) -> bool:
        """Whether the segment from ``start`` to ``end`` passes through the box."""
        entry, leave = 0.0, 1.0
        for coordinate, low, high in (
            (0, self.left, self.right),
            (1, self.bottom, self.top),
        ):
            step = end[coordinate] - start[coordinate]
            if abs(step) < 1e-12:
                if not low < start[coordinate] < high:
                    return False
                continue
            first = (low - start[coordinate]) / step
            second = (high - start[coordinate]) / step
            entry = max(entry, min(first, second))
            leave = min(leave, max(first, second))
        return entry < leave


def _segments_cross(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> bool:
    def side(origin: np.ndarray, target: np.ndarray, point: np.ndarray) -> float:
        return float(
            (target[0] - origin[0]) * (point[1] - origin[1])
            - (target[1] - origin[1]) * (point[0] - origin[0])
        )

    return (
        side(first_start, first_end, second_start)
        * side(first_start, first_end, second_end)
        < 0
        and side(second_start, second_end, first_start)
        * side(second_start, second_end, first_end)
        < 0
    )


@dataclass(frozen=True)
class MapPlacement:
    """Where the UMAP sits in the panel: map units to millimetres."""

    millimetres_per_unit: float
    origin: tuple[float, float]
    """The map position that is drawn in the lower left corner of the figure."""

    def to_millimetres(
        self, map_x: np.ndarray | float, map_y: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        return (
            (np.asarray(map_x) - self.origin[0]) * self.millimetres_per_unit,
            (np.asarray(map_y) - self.origin[1]) * self.millimetres_per_unit,
        )


def place_map(table: pd.DataFrame) -> MapPlacement:
    """The largest equal-aspect placement in which every complex is in the panel."""
    low_x, high_x = float(table.umap_x.min()), float(table.umap_x.max())
    low_y, high_y = float(table.umap_y.min()), float(table.umap_y.max())
    scale = min(
        (FIGURE_WIDTH - 2 * MAP_MARGIN) / (high_x - low_x),
        (FIGURE_HEIGHT - 2 * MAP_MARGIN) / (high_y - low_y),
    )
    return MapPlacement(
        millimetres_per_unit=scale,
        origin=(
            (low_x + high_x) / 2 - FIGURE_WIDTH / (2 * scale),
            (low_y + high_y) / 2 - FIGURE_HEIGHT / (2 * scale),
        ),
    )


@dataclass(frozen=True)
class ClusterOutline:
    """The ellipse that marks a cluster in the panel, in millimetres."""

    centre: tuple[float, float]
    width: float
    """Diameter along the long axis of the cluster."""
    height: float
    """Diameter across it."""
    angle: float
    """Direction of the long axis, in radians from the horizontal."""
    member_share_inside: float
    """Share of the cluster's complexes whose map position is inside the ellipse."""

    def contains(self, position_x: np.ndarray, position_y: np.ndarray) -> np.ndarray:
        """Which positions lie inside the ellipse."""
        offset_x = position_x - self.centre[0]
        offset_y = position_y - self.centre[1]
        along = offset_x * np.cos(self.angle) + offset_y * np.sin(self.angle)
        across = -offset_x * np.sin(self.angle) + offset_y * np.cos(self.angle)
        return (along / (self.width / 2)) ** 2 + (across / (self.height / 2)) ** 2 <= 1

    def rim_distance(self, direction: np.ndarray) -> float:
        """How far the rim is from the centre along a unit direction."""
        along = direction[0] * np.cos(self.angle) + direction[1] * np.sin(self.angle)
        across = -direction[0] * np.sin(self.angle) + direction[1] * np.cos(self.angle)
        return float(
            1.0
            / np.sqrt(
                (along / (self.width / 2)) ** 2 + (across / (self.height / 2)) ** 2
            )
        )

    def bounding_box(self) -> Rectangle:
        """The upright box that just holds the ellipse."""
        half_width = float(
            np.hypot(
                self.width / 2 * np.cos(self.angle),
                self.height / 2 * np.sin(self.angle),
            )
        )
        half_height = float(
            np.hypot(
                self.width / 2 * np.sin(self.angle),
                self.height / 2 * np.cos(self.angle),
            )
        )
        return Rectangle(
            self.centre[0] - half_width,
            self.centre[1] - half_height,
            2 * half_width,
            2 * half_height,
        )


def outline_cluster(
    table: pd.DataFrame, cluster: int, placement: MapPlacement
) -> ClusterOutline:
    """An ellipse fitted to the dense core of a cluster in the map.

    A cluster is found in the 15-dimensional embedding, so some of its members can
    lie elsewhere in the 2D map. The ellipse is centred on the median position;
    its axes are the principal axes of the ``ELLIPSE_CORE_SHARE`` of the members
    nearest to that centre and ``ELLIPSE_STANDARD_DEVIATIONS`` of their spread
    long, kept between ``ELLIPSE_MINIMUM_DIAMETER`` and ``ELLIPSE_MAXIMUM_DIAMETER``
    so that the ellipse can be seen in print.
    """
    members = table[table.cluster == cluster]
    members_x, members_y = placement.to_millimetres(members.umap_x, members.umap_y)
    centre = (float(np.median(members_x)), float(np.median(members_y)))
    offsets = np.column_stack([members_x - centre[0], members_y - centre[1]])
    distance = np.linalg.norm(offsets, axis=1)
    core = offsets[distance <= np.quantile(distance, ELLIPSE_CORE_SHARE)]
    if len(core) < 3:
        spread, axes = np.zeros(2), np.eye(2)
    else:
        spread, axes = np.linalg.eigh(np.cov(core.T))
    height, width = (
        float(
            np.clip(
                2 * ELLIPSE_STANDARD_DEVIATIONS * np.sqrt(max(variance, 0.0)),
                ELLIPSE_MINIMUM_DIAMETER,
                ELLIPSE_MAXIMUM_DIAMETER,
            )
        )
        for variance in spread
    )
    outline = ClusterOutline(
        centre=centre,
        width=width,
        height=height,
        angle=float(np.arctan2(axes[1, -1], axes[0, -1])),
        member_share_inside=0.0,
    )
    return replace(
        outline,
        member_share_inside=float(outline.contains(members_x, members_y).mean()),
    )


# --- Where the insets go ---------------------------------------------------------


def occupancy_table(
    points_x: np.ndarray, points_y: np.ndarray, outlines: list[ClusterOutline]
) -> np.ndarray:
    """A summed-area table of what an inset must not cover.

    Entry ``[i, j]`` is the number of complexes and of cells inside a cluster
    ellipse to the left of column ``i`` and below row ``j`` of a grid with cells
    of ``PLACEMENT_CELL`` millimetres.
    """
    edges_x = np.arange(0.0, FIGURE_WIDTH + PLACEMENT_CELL, PLACEMENT_CELL)
    edges_y = np.arange(0.0, FIGURE_HEIGHT + PLACEMENT_CELL, PLACEMENT_CELL)
    occupied, _, _ = np.histogram2d(points_x, points_y, bins=(edges_x, edges_y))
    centres_x = (edges_x[:-1] + PLACEMENT_CELL / 2)[:, None]
    centres_y = (edges_y[:-1] + PLACEMENT_CELL / 2)[None, :]
    for outline in outlines:
        occupied += outline.contains(centres_x, centres_y)
    return np.pad(occupied.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))


def free_positions(occupancy: np.ndarray, width: float, height: float) -> np.ndarray:
    """The lower left corners (one per millimetre) at which a box covers nothing.

    The box keeps ``PLACEMENT_CLEARANCE`` from everything in the occupancy table
    and ``FIGURE_MARGIN`` from the edge of the figure.
    """
    cells_x = int(np.ceil((width + 2 * PLACEMENT_CLEARANCE) / PLACEMENT_CELL))
    cells_y = int(np.ceil((height + 2 * PLACEMENT_CLEARANCE) / PLACEMENT_CELL))
    if cells_x >= occupancy.shape[0] or cells_y >= occupancy.shape[1]:
        return np.empty((0, 2))
    covered = (
        occupancy[cells_x:, cells_y:]
        - occupancy[:-cells_x, cells_y:]
        - occupancy[cells_x:, :-cells_y]
        + occupancy[:-cells_x, :-cells_y]
    )
    stride = max(round(1.0 / PLACEMENT_CELL), 1)
    index_x, index_y = np.nonzero(covered[::stride, ::stride] == 0)
    corners = np.column_stack([index_x, index_y]) * stride * PLACEMENT_CELL
    corners += PLACEMENT_CLEARANCE
    inside = (
        (corners[:, 0] >= FIGURE_MARGIN)
        & (corners[:, 1] >= FIGURE_MARGIN)
        & (corners[:, 0] + width <= FIGURE_WIDTH - FIGURE_MARGIN)
        & (corners[:, 1] + height <= FIGURE_HEIGHT - FIGURE_MARGIN)
    )
    return corners[inside]


@dataclass(frozen=True)
class Placement:
    """A place for an inset or for the colour key.

    An inset has a leader from the rim of its cluster's ellipse to its box; for
    the key, which has none, both ends of the leader are the centre of its box.
    """

    box: Rectangle
    leader_start: np.ndarray
    leader_end: np.ndarray
    cost: float
    """What the arrangement minimises: for an inset the length of its leader,
    a stretch over complexes counted more; for the key its distance to a corner."""


def _inset_candidates(
    occupancy: np.ndarray,
    size: tuple[float, float],
    outline: ClusterOutline,
    other_outlines: list[ClusterOutline],
) -> list[Placement]:
    """All free places of one inset, the one with the lowest cost first.

    A place is left out if its leader would be shorter than
    ``MINIMUM_LEADER_LENGTH`` or would run through another cluster's ellipse.
    """
    centre = np.asarray(outline.centre)
    occupied = np.diff(np.diff(occupancy, axis=0), axis=1) > 0
    closed = [other.bounding_box() for other in other_outlines]
    candidates = []
    for left, bottom in free_positions(occupancy, size[0], size[1]):
        box = Rectangle(float(left), float(bottom), size[0], size[1])
        end = box.entry_point(centre)
        reach = float(np.linalg.norm(end - centre))
        if reach < 1e-9:
            continue
        direction = (end - centre) / reach
        rim = outline.rim_distance(direction)
        if reach - rim < MINIMUM_LEADER_LENGTH:
            continue
        start = centre + rim * direction
        if any(ellipse_box.crossed_by(start, end) for ellipse_box in closed):
            continue
        steps = np.arange(PLACEMENT_CELL / 2, reach - rim, PLACEMENT_CELL)
        samples = start[None, :] + steps[:, None] * direction[None, :]
        cells = np.floor(samples / PLACEMENT_CELL).astype(np.int64)
        cells[:, 0] = np.clip(cells[:, 0], 0, occupied.shape[0] - 1)
        cells[:, 1] = np.clip(cells[:, 1], 0, occupied.shape[1] - 1)
        over_complexes = (
            float(occupied[cells[:, 0], cells[:, 1]].sum()) * PLACEMENT_CELL
        )
        candidates.append(
            Placement(
                box,
                start,
                end,
                cost=reach - rim + LEADER_OVER_COMPLEXES_WEIGHT * over_complexes,
            )
        )
    return sorted(candidates, key=lambda candidate: candidate.cost)


def _key_candidates(occupancy: np.ndarray) -> list[Placement]:
    """All free places of the colour key, the one nearest to a corner first."""
    candidates = []
    for left, bottom in free_positions(occupancy, KEY_SIZE[0], KEY_SIZE[1]):
        box = Rectangle(float(left), float(bottom), KEY_SIZE[0], KEY_SIZE[1])
        to_corner = float(
            np.hypot(
                min(box.left, FIGURE_WIDTH - box.right),
                min(box.bottom, FIGURE_HEIGHT - box.top),
            )
        )
        candidates.append(Placement(box, box.centre, box.centre, cost=to_corner))
    return sorted(candidates, key=lambda candidate: candidate.cost)


def _leaders_compatible(candidate: Placement, placed: list[Placement]) -> bool:
    """Whether no leader runs through a box or crosses another leader."""
    for other in placed:
        if other.box.crossed_by(candidate.leader_start, candidate.leader_end):
            return False
        if candidate.box.crossed_by(other.leader_start, other.leader_end):
            return False
        if _segments_cross(
            candidate.leader_start,
            candidate.leader_end,
            other.leader_start,
            other.leader_end,
        ):
            return False
    return True


def _best_compatible(
    candidates: list[Placement], reaches: np.ndarray, placed: list[Placement]
) -> Placement | None:
    """The candidate with the lowest cost that keeps clear of what is placed.

    ``reaches`` holds the corners of every candidate's box with its clearance.
    """
    clear = np.ones(len(reaches), dtype=bool)
    for other in placed:
        clear &= ~(
            (reaches[:, 0] < other.box.right)
            & (other.box.left < reaches[:, 2])
            & (reaches[:, 1] < other.box.top)
            & (other.box.bottom < reaches[:, 3])
        )
    return next(
        (
            candidates[index]
            for index in np.flatnonzero(clear)
            if _leaders_compatible(candidates[index], placed)
        ),
        None,
    )


def _refined(
    arrangement: list[Placement],
    candidates: list[list[Placement]],
    reaches: list[np.ndarray],
) -> list[Placement]:
    """Move single items and pairs of items for as long as the arrangement gains.

    A pair is taken out together and put back in either order, which lets two
    items exchange the places they compete for.
    """
    best = list(arrangement)
    improved = True
    while improved:
        improved = False
        for item in range(len(best)):
            others = best[:item] + best[item + 1 :]
            better = _best_compatible(candidates[item], reaches[item], others)
            if better is not None and better.cost < best[item].cost - 1e-9:
                best[item] = better
                improved = True
        for first, second in itertools.permutations(range(len(best)), 2):
            others = [
                placement
                for item, placement in enumerate(best)
                if item not in (first, second)
            ]
            moved_first = _best_compatible(candidates[first], reaches[first], others)
            if moved_first is None:
                continue
            moved_second = _best_compatible(
                candidates[second], reaches[second], [*others, moved_first]
            )
            if moved_second is None:
                continue
            if (
                moved_first.cost**2 + moved_second.cost**2
                < best[first].cost ** 2 + best[second].cost ** 2 - 1e-9
            ):
                best[first], best[second] = moved_first, moved_second
                improved = True
    return best


def arrange(candidates: list[list[Placement]]) -> list[Placement]:
    """One place per item (the insets and the key) such that nothing collides.

    Items are placed one after the other, each at its candidate with the lowest
    cost that is compatible with those placed before. This is repeated for
    ``PLACEMENT_ORDER_COUNT`` orders (a fixed random sequence) and the result with
    the smallest sum of squared costs is kept, which avoids single long leaders.
    At the end single items and pairs are moved for as long as that sum falls.

    Raises:
        ValueError: if the items cannot all be placed.
    """
    reaches = [
        np.array(
            [
                (
                    candidate.box.left - PLACEMENT_CLEARANCE,
                    candidate.box.bottom - PLACEMENT_CLEARANCE,
                    candidate.box.right + PLACEMENT_CLEARANCE,
                    candidate.box.top + PLACEMENT_CLEARANCE,
                )
                for candidate in item_candidates
            ]
        ).reshape(-1, 4)
        for item_candidates in candidates
    ]
    random = np.random.default_rng(0)
    best: list[Placement] | None = None
    best_penalty = np.inf
    for _ in range(PLACEMENT_ORDER_COUNT):
        placed: dict[int, Placement] = {}
        penalty = 0.0
        for item in random.permutation(len(candidates)):
            chosen = _best_compatible(
                candidates[item], reaches[item], list(placed.values())
            )
            if chosen is None or penalty + chosen.cost**2 >= best_penalty:
                break
            placed[int(item)] = chosen
            penalty += chosen.cost**2
        else:
            best = [placed[item] for item in range(len(candidates))]
            best_penalty = penalty
    if best is None:
        raise ValueError(
            f"{len(candidates)} insets and keys do not fit into the free space of the panel"
        )
    return _refined(best, candidates, reaches)


# --- The figure ------------------------------------------------------------------


def metal_colour(atomic_number: int) -> tuple[float, float, float]:
    """The hue of the metal's row in the shade of its periodic group."""
    name, lightest, darkest = ROW_COLOUR_RAMPS[metal_row(atomic_number)]
    position = (periodic_group(atomic_number) - 3) / 9
    red, green, blue, _ = matplotlib.colormaps[name](
        lightest + (darkest - lightest) * position
    )
    return (float(red), float(green), float(blue))


def register_figure_font() -> str:
    """Make the font of the manuscript known to matplotlib and return its name.

    matplotlib's font cache can predate the installation of the font, so its
    files are looked up on the system and registered for this run.
    """
    known = {entry.name for entry in font_manager.fontManager.ttflist}
    if FONT_FAMILY not in known:
        for path in font_manager.findSystemFonts():
            if FONT_FILE_STEM in Path(path).name.lower():
                font_manager.fontManager.addfont(path)
        known = {entry.name for entry in font_manager.fontManager.ttflist}
    if FONT_FAMILY in known:
        return FONT_FAMILY
    logger.warning("%s is not installed: using %s", FONT_FAMILY, FALLBACK_FONT_FAMILY)
    return FALLBACK_FONT_FAMILY


def _readable_label(motif: Motif) -> str:
    """The motif label wrapped to the width of an inset.

    The hapticity is set as an upright eta with a mathtext superscript, since the
    font of the figure has no superscript digits.
    """
    label = motif.label.replace("\n", " ")
    label = label.replace("$\\eta^5$", "η⁵").replace("$\\eta^6$", "η⁶")
    wrapped = "\n".join(textwrap.wrap(label, width=20, break_on_hyphens=False))
    return wrapped.replace("η⁵", "$\\mathregular{η^5}$").replace(
        "η⁶", "$\\mathregular{η^6}$"
    )


def _text_size(figure: Figure, text: str, font_size: float) -> tuple[float, float]:
    """Width and height of a text in millimetres."""
    probe = figure.text(0.0, 0.0, text, fontsize=font_size, linespacing=1.1)
    extent = probe.get_window_extent()
    probe.remove()
    return (
        extent.width / figure.dpi * MILLIMETRES_PER_INCH,
        extent.height / figure.dpi * MILLIMETRES_PER_INCH,
    )


#: Size of the colour key: a row label, ten cells, and below them the group
#: numbers and the entry for complexes without a cluster.
KEY_ROW_LABEL_WIDTH = 6.0
KEY_FOOTER_HEIGHT = 8.5
KEY_SIZE = (
    KEY_ROW_LABEL_WIDTH + 10 * KEY_CELL_WIDTH,
    3 * KEY_CELL_HEIGHT + KEY_FOOTER_HEIGHT,
)


def _draw_key(axes: Axes, box: Rectangle, unassigned_share: float) -> None:
    """The d block as a colour key: rows 3d to 5d, groups 3 to 12."""
    for line, row in enumerate(ROW_COLOUR_RAMPS):
        cell_bottom = box.top - (line + 1) * KEY_CELL_HEIGHT
        axes.text(
            box.left + KEY_ROW_LABEL_WIDTH - 1.2,
            cell_bottom + KEY_CELL_HEIGHT / 2,
            row,
            fontsize=FONT_SIZE,
            color=INK,
            ha="right",
            va="center_baseline",
        )
        for group in range(3, 13):
            atomic_number = metal_in(row, group)
            colour = metal_colour(atomic_number)
            cell_left = box.left + KEY_ROW_LABEL_WIDTH + (group - 3) * KEY_CELL_WIDTH
            axes.add_patch(
                RectanglePatch(
                    (cell_left, cell_bottom),
                    KEY_CELL_WIDTH,
                    KEY_CELL_HEIGHT,
                    facecolor=colour,
                    edgecolor=INK,
                    linewidth=0.3,
                )
            )
            luminance = 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]
            axes.text(
                cell_left + KEY_CELL_WIDTH / 2,
                cell_bottom + KEY_CELL_HEIGHT / 2,
                chemical_symbols[atomic_number],
                fontsize=FONT_SIZE,
                color=INK if luminance > 0.45 else "white",
                ha="center",
                va="center_baseline",
            )
            if line == 2:
                axes.text(
                    cell_left + KEY_CELL_WIDTH / 2,
                    cell_bottom - 0.6,
                    str(group),
                    fontsize=FONT_SIZE,
                    color=INK,
                    ha="center",
                    va="top",
                )
    swatch_left = box.left + KEY_ROW_LABEL_WIDTH
    axes.add_patch(
        RectanglePatch(
            (swatch_left, box.bottom + 0.3),
            KEY_CELL_WIDTH,
            2.6,
            facecolor=UNASSIGNED_COLOUR,
            edgecolor=INK,
            linewidth=0.3,
        )
    )
    axes.text(
        swatch_left + KEY_CELL_WIDTH + 1.2,
        box.bottom + 1.6,
        f"no cluster ({100 * unassigned_share:.0f} %)",
        fontsize=FONT_SIZE,
        color=INK,
        va="center_baseline",
    )


def draw_figure(
    table: pd.DataFrame,
    chosen: list[ChosenCluster],
    molecules: dict[int, Atoms],
    purity: ClusterPurity,
) -> tuple[Figure, list[ClusterOutline]]:
    """The figure and the outline of every circled cluster."""
    font_family = register_figure_font()
    matplotlib.rcParams.update(
        {
            "font.family": font_family,
            "font.size": FONT_SIZE,
            # Superscripts are set by mathtext in the font of the figure.
            "mathtext.fontset": "custom",
            "mathtext.rm": font_family,
            # TrueType outlines, so that the fonts are embedded and stay editable.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure = plt.figure(
        figsize=(
            FIGURE_WIDTH / MILLIMETRES_PER_INCH,
            FIGURE_HEIGHT / MILLIMETRES_PER_INCH,
        )
    )
    # One axes over the whole figure, in millimetres from the lower left corner.
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_axis_off()

    placement = place_map(table)
    points_x, points_y = placement.to_millimetres(table.umap_x, table.umap_y)
    unassigned = (table.cluster < 0).to_numpy()
    axes.scatter(
        points_x[unassigned],
        points_y[unassigned],
        color=UNASSIGNED_COLOUR,
        s=SCATTER_MARKER_AREA,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    # Shuffled, so that no metal is systematically drawn over another.
    order = np.random.default_rng(0).permutation(np.flatnonzero(~unassigned))
    colour_of_metal = {
        int(number): metal_colour(int(number))
        for number in table.metal_atomic_number.unique()
    }
    axes.scatter(
        points_x[order],
        points_y[order],
        c=[
            colour_of_metal[number]
            for number in table.metal_atomic_number.to_numpy()[order]
        ],
        s=SCATTER_MARKER_AREA,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )

    outlines = [outline_cluster(table, item.cluster, placement) for item in chosen]
    occupancy = occupancy_table(points_x, points_y, outlines)

    drawings = [
        prepare_structure_drawing(molecules[item.example_row]) for item in chosen
    ]
    images = [
        render_structure(
            drawing,
            STRUCTURE_MILLIMETRES_PER_ANGSTROM
            * RASTER_DOTS_PER_INCH
            / MILLIMETRES_PER_INCH,
        )
        for drawing in drawings
    ]
    labels = [_readable_label(item.motif) for item in chosen]
    shares = [f"{100 * item.share:.0f} % of {item.size:,}" for item in chosen]
    label_sizes = [_text_size(figure, label, LABEL_FONT_SIZE) for label in labels]
    share_sizes = [_text_size(figure, share, FONT_SIZE) for share in shares]
    text_gap = 0.7
    image_sizes = [
        (
            image.shape[1] / RASTER_DOTS_PER_INCH * MILLIMETRES_PER_INCH,
            image.shape[0] / RASTER_DOTS_PER_INCH * MILLIMETRES_PER_INCH,
        )
        for image in images
    ]
    sizes = [
        (
            max(image_size[0], label_size[0], share_size[0]),
            image_size[1] + label_size[1] + share_size[1] + 2 * text_gap,
        )
        for image_size, label_size, share_size in zip(
            image_sizes, label_sizes, share_sizes, strict=True
        )
    ]
    *insets, key = arrange(
        [
            _inset_candidates(
                occupancy,
                size,
                outline,
                [other for other in outlines if other is not outline],
            )
            for size, outline in zip(sizes, outlines, strict=True)
        ]
        + [_key_candidates(occupancy)]
    )
    _draw_key(axes, key.box, purity.unassigned_share)

    for index, inset in enumerate(insets):
        outline, box = outlines[index], inset.box
        axes.add_patch(
            Ellipse(
                outline.centre,
                width=outline.width,
                height=outline.height,
                angle=float(np.degrees(outline.angle)),
                fill=False,
                edgecolor=INK,
                linewidth=0.6,
                zorder=4,
            )
        )
        axes.add_patch(
            FancyArrowPatch(
                posA=(float(inset.leader_start[0]), float(inset.leader_start[1])),
                posB=(float(inset.leader_end[0]), float(inset.leader_end[1])),
                arrowstyle="-|>",
                mutation_scale=7,
                shrinkA=0,
                shrinkB=2,
                color=INK,
                linewidth=0.6,
                zorder=4,
            )
        )
        centre_x = box.left + box.width / 2
        image_width, image_height = image_sizes[index]
        axes.imshow(
            images[index],
            extent=(
                centre_x - image_width / 2,
                centre_x + image_width / 2,
                box.top - image_height,
                box.top,
            ),
            interpolation="none",
            zorder=5,
        )
        label_top = box.top - image_height - text_gap
        axes.text(
            centre_x,
            label_top,
            labels[index],
            fontsize=LABEL_FONT_SIZE,
            color=INK,
            ha="center",
            va="top",
            linespacing=1.1,
        )
        axes.text(
            centre_x,
            label_top - label_sizes[index][1] - text_gap,
            shares[index],
            fontsize=FONT_SIZE,
            color=INK,
            ha="center",
            va="top",
        )
    axes.set_xlim(0.0, FIGURE_WIDTH)
    axes.set_ylim(0.0, FIGURE_HEIGHT)
    axes.set_aspect("equal")
    return figure, outlines


# --- The record written next to the figure ---------------------------------------


class ClusterRecord(BaseModel):
    """One circled cluster of the figure."""

    motif: str
    cluster: int
    size: int
    share_with_motif: float
    share_in_dataset: float
    share_of_motif_in_cluster: float
    clusters_reaching_minimum_share: int
    metals: dict[str, float]
    example_row: int
    example_formula: str
    share_of_members_inside_ellipse: float


class FigureRecord(BaseModel):
    """The numbers the figure and its caption state."""

    complexes: int
    clusters: int
    share_without_cluster: float
    minimum_share: float
    maximum_example_atoms: int
    median_share_of_most_common_metal: float
    share_of_clusters_with_one_metal_above_80_percent: float
    share_of_clustered_complexes_in_those_clusters: float
    dataset_most_common_metal: str
    dataset_share_of_most_common_metal: float
    width_millimetres: float
    height_millimetres: float
    circled_clusters: list[ClusterRecord]


def build_record(
    table: pd.DataFrame,
    chosen: list[ChosenCluster],
    outlines: list[ClusterOutline],
    molecules: dict[int, Atoms],
    purity: ClusterPurity,
    minimum_share: float,
    maximum_example_atoms: int,
) -> FigureRecord:
    uniform = purity.most_common_metal_share >= 0.8
    return FigureRecord(
        complexes=len(table),
        clusters=len(purity.clusters),
        share_without_cluster=round(purity.unassigned_share, 4),
        minimum_share=minimum_share,
        maximum_example_atoms=maximum_example_atoms,
        median_share_of_most_common_metal=round(
            float(np.median(purity.most_common_metal_share)), 3
        ),
        share_of_clusters_with_one_metal_above_80_percent=round(
            float(uniform.mean()), 3
        ),
        share_of_clustered_complexes_in_those_clusters=round(
            float(purity.sizes[uniform].sum() / purity.sizes.sum()), 3
        ),
        dataset_most_common_metal=purity.dataset_most_common_metal,
        dataset_share_of_most_common_metal=round(
            purity.dataset_most_common_metal_share, 3
        ),
        width_millimetres=FIGURE_WIDTH,
        height_millimetres=FIGURE_HEIGHT,
        circled_clusters=[
            ClusterRecord(
                motif=item.motif.label.replace("\n", " "),
                cluster=item.cluster,
                size=item.size,
                share_with_motif=round(item.share, 3),
                share_in_dataset=round(item.dataset_share, 3),
                share_of_motif_in_cluster=round(item.motif_coverage, 3),
                clusters_reaching_minimum_share=item.qualifying_cluster_count,
                metals={
                    metal: round(share, 3) for metal, share in item.metal_shares.items()
                },
                example_row=item.example_row,
                example_formula=molecules[item.example_row].get_chemical_formula(),
                share_of_members_inside_ellipse=round(outline.member_share_inside, 3),
            )
            for item, outline in zip(chosen, outlines, strict=True)
        ],
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="descriptor analysis output directory (its output_root)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/dais/fs/scratch/wedigs/remedi/pretraining/tmqm"),
    )
    parser.add_argument(
        "--cluster-size", type=int, default=50, help="HDBSCAN min_cluster_size"
    )
    parser.add_argument("--minimum-share", type=float, default=0.8)
    parser.add_argument("--maximum-example-atoms", type=int, default=45)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="directory for the figure (default: the run directory)",
    )
    arguments = parser.parse_args()

    analysis = arguments.run
    output = arguments.output or analysis
    output.mkdir(parents=True, exist_ok=True)
    motif_table = analysis / MOTIF_TABLE_FILE
    if motif_table.is_file():
        table = pd.read_parquet(motif_table)
    else:
        table = build_motif_table(
            arguments.run, arguments.dataset, arguments.cluster_size
        )
        table.to_parquet(motif_table)

    chosen = choose_clusters(
        table, arguments.minimum_share, arguments.maximum_example_atoms
    )
    if not chosen:
        raise SystemExit("no motif has a cluster of the requested purity")
    purity = summarise_cluster_purity(table)
    rows = sorted(item.example_row for item in chosen)
    structures = (
        Dataset.open(arguments.dataset).read_structures(np.asarray(rows)).to_atoms()
    )
    molecules = dict(zip(rows, structures, strict=True))

    figure, outlines = draw_figure(table, chosen, molecules, purity)
    figure.savefig(output / f"{FIGURE_STEM}.pdf", dpi=RASTER_DOTS_PER_INCH)
    figure.savefig(output / f"{FIGURE_STEM}.png", dpi=RASTER_DOTS_PER_INCH)
    record = build_record(
        table,
        chosen,
        outlines,
        molecules,
        purity,
        arguments.minimum_share,
        arguments.maximum_example_atoms,
    )
    summary = yaml.safe_dump(record.model_dump(), sort_keys=False)
    (output / f"{FIGURE_STEM}.yaml").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
