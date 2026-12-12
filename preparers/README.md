# Benchmark preparers

Each preparer turns one public source into prepared benchmark bundles
(`BENCHMARK_DATA_FORMAT.md`) or, for ChiralCat, into the curated dataset a
structure source of `remedi-data` reads. They used to live in the separate `remedi-data` and
`chiral_cat_cleaning` repositories and are now members of this repository's uv
workspace, each with its own `pyproject.toml`.

| directory | package | entry point | writes |
|---|---|---|---|
| `tdc/` | `remedi-prepare-tdc` | `prepare-tdc` | 22 `smiles`-stage bundles in `benchmark_data/bundles/` |
| `moleculenet/` | `remedi-prepare-moleculenet` | `prepare-moleculenet` | 10 bundles from the pinned DeepChem S3 files (`--download` fetches missing ones) |
| `polaris/` | `remedi-prepare-polaris` | `prepare-polaris` | 5 bundles from the parquets `dump_polaris.py` writes to `benchmark_data/raw/polaris/` |
| `chiralcat/` | `chiralcat-dataset` | `build-chiralcat-dataset` | the curated dataset in `benchmark_data/curated/chiralcat/` |

QM9-OR ships structures, so it is not a preparer here but a structure source
of `remedi-data` (`preparation/structures/sources/qm9or.py`), written straight
into the dataset format by
`configs/dataset_creation/qm9or/prepare_benchmark.yaml`.

ChiralCat takes two steps. `build-chiralcat-dataset` cleans the source pickles
into the curated files, and the structure source
`preparation/structures/sources/chiralcat.py` writes those into the dataset
format (one five-class label, stratified molecule folds) with
`configs/dataset_creation/chiralcat/prepare_benchmark.yaml`.

## Data

Nothing under `benchmark_data/` at the repository root is committed:

```
benchmark_data/
  raw/<source>/        pinned downloads and source files a preparer reads
  bundles/<dataset>/   prepared bundles
  curated/<source>/    intermediate curated datasets (ChiralCat)
```

What stays in git is what makes the benchmarks reproducible and is small: the
preparers and the sha256 pins of every input (in each preparer's config or
provenance). The data itself is to be published
separately (build-order step 11).

## Running

From the repository root, with the venv synced once by
`uv sync --all-packages --all-extras`:

```
uv run --no-sync prepare-tdc [--only HIA_Hou ...]
uv run --no-sync prepare-moleculenet [--download] [--only esol ...]
uv run preparers/polaris/dump_polaris.py      # own PEP 723 env (polaris-lib pins zarr<3)
uv run --no-sync prepare-polaris [--only polaris_adme_fang ...]
uv run --no-sync build-chiralcat-dataset
uv run --no-sync pytest preparers/tdc
uv run --no-sync pytest preparers/moleculenet
uv run --no-sync pytest preparers/polaris
uv run --no-sync pytest preparers/chiralcat
```

Each preparer's suite runs on its own: their `conftest` modules share a name,
so one pytest session cannot collect them together.
