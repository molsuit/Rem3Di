"""The transition-metal figure of the paper from one tmQM descriptor analysis run.

Reads the chemiscope export of a descriptor analysis run on tmQM (the 2D UMAP
and the HDBSCAN cluster of every complex), finds for each ligand motif of the
figure the cluster that holds it most purely, and draws the UMAP coloured by the
metal with that cluster circled and one of its complexes next to it. The share of
the cluster that has the motif is printed in the label, so that an inset is a
measured statement about its cluster, not an example picked by eye.

    uv run --no-sync python scripts/evaluation/plot_tmqm_cluster_figure.py \
        --run /dais/fs/scratch/wedigs/remedi/eval_runs/descriptor_analysis/tmqm_tmqm_and_benchmark_conformers

Writes ``tmqm_cluster_figure.{pdf,png}``, ``tmqm_cluster_figure.yaml`` (the chosen
clusters) and ``structure_motifs.parquet`` (the motif flags of every complex, reused
by the next call) into the run's output directory (its ``output_root``; runs made
before 2026-12-12, inside the eval manifest, keep it in ``<run>/descriptor_analysis``).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ase import Atoms
from ase.data import atomic_numbers
from ase.visualize.plot import plot_atoms
from matplotlib.patches import ConnectionPatch, Ellipse

from remedi_data.chemistry.tmqm_chemical_features import (
    compute_metal_environment_features,
)
from remedi_data.dataset import Dataset
from remedi_eval.descriptor_analysis.tmqm_clustering_utils import (
    get_tm_colormap,
)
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


@dataclass(frozen=True)
class ChosenCluster:
    motif: Motif
    cluster: int
    size: int
    share: float
    dataset_share: float
    metals: str
    example_row: int


def choose_clusters(
    table: pd.DataFrame, minimum_share: float, maximum_example_atoms: int
) -> list[ChosenCluster]:
    """For every motif the largest unused cluster in which its share reaches ``minimum_share``.

    A motif no cluster holds that purely is left out (and logged with its best share).
    """
    clustered = table[table.cluster >= 0]
    sizes = clustered.groupby("cluster").size()
    chosen: list[ChosenCluster] = []
    used: set[int] = set()
    for motif in FIGURE_MOTIFS:
        has_motif = table[motif.name]
        shares = has_motif[clustered.index].groupby(clustered.cluster).mean()
        candidates = shares[(shares >= minimum_share) & ~shares.index.isin(used)]
        if candidates.empty:
            logger.warning(
                "%s: no cluster reaches a share of %.2f (best %.2f)",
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
                metals=", ".join(
                    f"{metal} {share:.0%}" for metal, share in metal_counts.items()
                ),
                example_row=int(distance.idxmin()),
            )
        )
    return chosen


def draw_figure(
    table: pd.DataFrame, chosen: list[ChosenCluster], molecules: dict[int, Atoms]
) -> plt.Figure:
    from scipy.optimize import linear_sum_assignment

    figure = plt.figure(figsize=(13, 13))
    main = figure.add_axes((0.2, 0.2, 0.6, 0.6))
    colormap, norm = get_tm_colormap()
    main.scatter(
        table.umap_x,
        table.umap_y,
        c=table.metal_atomic_number,
        cmap=colormap,
        norm=norm,
        s=0.3,
        alpha=0.6,
        linewidths=0,
        rasterized=True,
    )
    main.set_axis_off()
    for row, colour in (("3d", "tab:green"), ("4d", "tab:blue"), ("5d", "tab:red")):
        figure.text(
            0.02,
            0.02 + 0.018 * ("5d", "4d", "3d").index(row),
            f"{row} metal centre",
            color=colour,
            fontsize=11,
        )
    span_x = float(np.ptp(main.get_xlim()))
    span_y = float(np.ptp(main.get_ylim()))

    # The circle marks the dense core of the cluster in the 2D map (a cluster of the
    # 15-D embedding can have stray members elsewhere in 2D).
    centres, extents = [], []
    for item in chosen:
        members = table[table.cluster == item.cluster]
        quartiles_x = np.percentile(members.umap_x, [25, 50, 75])
        quartiles_y = np.percentile(members.umap_y, [25, 50, 75])
        centres.append((quartiles_x[1], quartiles_y[1]))
        extents.append(
            (
                float(
                    np.clip(
                        2.5 * (quartiles_x[2] - quartiles_x[0]),
                        0.03 * span_x,
                        0.12 * span_x,
                    )
                ),
                float(
                    np.clip(
                        2.5 * (quartiles_y[2] - quartiles_y[0]),
                        0.03 * span_y,
                        0.12 * span_y,
                    )
                ),
            )
        )

    # Insets sit on a ring; each cluster gets the slot nearest to it, so the
    # connecting lines stay short and do not cross the map.
    inset_size = 0.14
    slot_angles = -math.pi + (np.arange(len(chosen)) + 0.5) * 2 * math.pi / len(chosen)
    slots = np.column_stack(
        [0.5 + 0.41 * np.cos(slot_angles), 0.48 + 0.40 * np.sin(slot_angles)]
    )
    to_figure = figure.transFigure.inverted()
    centres_in_figure = to_figure.transform(
        main.transData.transform(np.asarray(centres))
    )
    cost = np.linalg.norm(centres_in_figure[:, None, :] - slots[None, :, :], axis=2)
    cluster_order, slot_order = linear_sum_assignment(cost)

    for position, slot in zip(cluster_order, slot_order, strict=True):
        item = chosen[position]
        inset = figure.add_axes(
            (
                slots[slot, 0] - inset_size / 2,
                slots[slot, 1] - inset_size / 2,
                inset_size,
                inset_size,
            )
        )
        plot_atoms(
            molecules[item.example_row], ax=inset, rotation="20x,30y,0z", radii=0.5
        )
        inset.set_axis_off()
        inset.set_title(
            f"{item.motif.label}\n{item.share:.0%} of {item.size:,} ({item.metals})",
            fontsize=9,
        )
        main.add_patch(
            Ellipse(
                centres[position],
                width=extents[position][0],
                height=extents[position][1],
                fill=False,
                edgecolor="black",
                linewidth=1.2,
            )
        )
        figure.add_artist(
            ConnectionPatch(
                xyA=centres[position],
                coordsA=main.transData,
                xyB=(0.5, 0.5),
                coordsB=inset.transAxes,
                arrowstyle="-",
                color="black",
                linewidth=0.8,
                shrinkA=12,
                shrinkB=60,
            )
        )
    return figure


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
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
    arguments = parser.parse_args()

    output = arguments.run
    motif_table = output / MOTIF_TABLE_FILE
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
    rows = sorted(item.example_row for item in chosen)
    structures = (
        Dataset.open(arguments.dataset).read_structures(np.asarray(rows)).to_atoms()
    )
    molecules = dict(zip(rows, structures, strict=True))

    figure = draw_figure(table, chosen, molecules)
    for suffix in ("pdf", "png"):
        figure.savefig(output / f"{FIGURE_STEM}.{suffix}", dpi=200)
    summary = [
        {
            "motif": item.motif.label.replace("\n", " "),
            "cluster": item.cluster,
            "size": item.size,
            "share_with_motif": round(item.share, 3),
            "share_in_dataset": round(item.dataset_share, 3),
            "metals": item.metals,
            "example_row": item.example_row,
        }
        for item in chosen
    ]
    (output / f"{FIGURE_STEM}.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False)
    )
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
