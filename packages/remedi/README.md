# Rem3Di: REpresentation learning for Molecules with 3D Information

<div align="center">
  <b>Learning smooth, chiral 3D molecular representations from equivariant atomistic foundation models</b>
  <br> <br>
  <a href="https://www.linkedin.com/in/steffen-wedig/" target="_blank">Steffen&nbsp;Wedig</a> &emsp; <b>&middot;</b> &emsp;
  <a href="https://www.felixburton.com" target="_blank">Felix&nbsp;Burton</a> &emsp; <b>&middot;</b> &emsp;
  <a href="https://www.linkedin.com/in/rokas-elijošius-9148a8147/" target="_blank">Rokas&nbsp;Elijošius</a><sup>*</sup> &emsp; <b>&middot;</b> &emsp;
  <a href="https://www.phy.cam.ac.uk/profile/dr-christoph-schran/" target="_blank">Christoph&nbsp;Schran</a><sup>*</sup> &emsp; <b>&middot;</b> &emsp;
  <a href="https://www.larsschaaf.com" target="_blank">Lars&nbsp;L.&nbsp;Schaaf</a><sup>*</sup>
  <br> <br>
  <a href="https://arxiv.org/abs/2607.19977" target="_blank"><img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-red"></a>
  &emsp;
  <a href="https://molsuit.github.io/Rem3Di/" target="_blank"><img alt="Documentation" src="https://img.shields.io/badge/Documentation-online-blue"></a>
  <br> <br>
</div>

<div align="center">
    <img width="600" alt="Rem3Di" src="https://raw.githubusercontent.com/molsuit/Rem3Di/b2574870bb4d10b00693b6af24661d25a30b9e84/docs/header-rem3di.jpg"/>
</div>


## Documentation

📖 Full usage docs (installation, quickstart, evaluating models, training
downstream heads, training from scratch, and concepts) are online at
**<https://molsuit.github.io/Rem3Di/>**.



## Setup

Install with [uv](https://docs.astral.sh/uv/) (requires Python >=3.12):

```bash
uv pip install remedi                     # PyTorch + cuEquivariance, descriptors on CPU or GPU
uv pip install "remedi[cuda]"             # adds the cuEquivariance GPU kernels
uv pip install "remedi[telemetry]"        # adds Weights & Biases logging of training runs
uv pip install "remedi-eval[descriptor-analysis]"  # tmQM chemistry and chemiscope exports
```

Or with pip:

```bash
pip install remedi
```

See the [installation docs](https://molsuit.github.io/Rem3Di/) for extras, GPU builds, and full detail.

## Using a pretrained REM3DI checkpoint

Use the same directory for inference and fine-tuning. The benchmark presets
look for `models/rem3di-drug-256` or `models/rem3di-tmc-256` relative to the
working directory. Version 2 packages contain `model.yaml` and `weights.safetensors`. The latter
includes the frozen MACE feature layers, the atomic and geometric preprocessors
and the encoder. No separate MACE download or featurizer override is needed.
The package generates descriptors and does not include MACE energy or force heads.

This example computes a 256-dimensional descriptor for benzene on CPU.

```python
from pathlib import Path

from ase.build import molecule
from remedi.inference import InferenceSettings, RemediCalculator

settings = InferenceSettings(device="cpu", compile=False, loader_workers=0)
calculator = RemediCalculator.load(Path("models/rem3di-drug-256"), settings)
descriptors = calculator.embed_atoms([molecule("C6H6")])
```

For supervised training, use this block in a fine-tuning preset.

```yaml
model:
  kind: remedi
  name: drug_like_1m_per_atom_256
  model_directory: models/rem3di-drug-256
  encoder_weights: pretrained
```

Choose head-only training, LoRA or full fine-tuning under `adaptation`.
All three keep MACE frozen. To repeat the random encoder control, set
`encoder_weights: reinitialised`. This retains the pretrained preprocessors.
The `deep_set` and `molecular_representation_mlp` controls also take a
`model_directory`. Before running an existing DAIS preset, set the dataset
and output paths to local locations and use a fresh output directory for v2.
Exploratory checkpoints such as the other TMC noise levels need separate exports.

To convert an internal pretraining run, use
`uv run python scripts/export_model.py RUN OUTPUT --device cpu`.
If the run's source MACE directory moved, add `--featurizer-directory PATH`
to the conversion command. The exporter checks the descriptors against the original run on six molecules.
Keep the original training files for resuming training.

## Preparing the MACE featurizer for pretraining
For pretraining, set `mace_config.model_path` to a standalone MACE checkpoint
or a full REM3DI checkpoint. Both use `model.yaml` and `weights.safetensors`.
The YAML identifies the model as `kind: mace_featurizer` or `kind: remedi`.
The MACE reader verifies the file checksum and loads only `featurizer.*` tensors.
A standalone checkpoint has no REM3DI encoder.

To create a standalone checkpoint from MACE-OFF23 or MACE-POLAR-1, run the
following command with the workspace's `mace` dependency group installed.
Existing standalone PyTorch exports need to be regenerated from the original
MACE model in a new directory.

```bash
uv run python scripts/export_mace_featurizer.py models/MACE-POLAR-1-M.model models/mace-polar-1-m
```

The export checks that the featurizer's features equal the full model's (float64).

## Download the REM3DI benchmarks

From a checkout, download QM9-OR, ChiralCat, TMC polymerization and iridium
luminescence with their structures, labels and splits. For private datasets,
sign in to Hugging Face with an account that has access.

```bash
uv run --package remedi-data --no-default-groups python scripts/dataset_creation/fetch_release_datasets.py --output benchmarks
```

Append `--datasets tmc_polymerization ir_luminescence` to fetch only the two
metal complex benchmarks. The other dataset names are `qm9or` and `chiralcat`.
Use the printed `eval_root` for evaluation or fine-tuning. The downloader
checks each pinned release before installing it and verifies existing files
offline. If verification fails, use a fresh output directory to keep the
original files intact.

## Raw dataset download
We work with a number of different datasets for benchmarking Rem3Di.

Scripts to download these datasets from can be found in scripts/dataset_download. All scripts take the target destination folder as their first argument.

Example: Geom Drugs can be downloaded by:

```bash
mkdir raw_datasets
bash scripts/dataset_download/download_geomdrugs.sh ./raw_datasets
```

## Generating a Dataset for Training
TL;DR: a preparer writes each corpus once as a dataset (`scripts/dataset_creation/prepare_structures.py`), subsets of it are selections (`scripts/dataset_creation/select_structures.py`), and a pretraining config names a mixture of datasets and selections (`configs/training/mixture_smoke/` has two examples).


### Dataset Overview
A dataset is a directory with four files:

- `dataset.yaml`: the spec (`DatasetSpec`): labels, SMILES columns, evaluation settings.
- `table.parquet`: one row per structure, in `structure_id` order, with the ids (`structure_id`, `molecule_id`, `stereoisomer_id`), `total_charge`, `multiplicity`, the SMILES, the labels and the split columns.
- `structures.atp`: the frames, one [atompack](https://github.com/LeMaterial/atompack) record per table row (positions as float32, atomic numbers as uint8). The file is memory-mapped, so a single structure reads in microseconds and data-loader workers share it through the page cache.
- `provenance.yaml`: how the dataset was made, and its hashes.

`remedi_data.dataset.Dataset` (`packages/remedi-data/remedi_data/dataset/`) opens a dataset directory; `Dataset.read_structures()` returns `Structures`, the in-memory form (flat `positions` and `atomic_numbers` with a pointer `ptr`, plus `total_charge` and `multiplicity` from the table).

### Dataset Generation
Every corpus has a preparer under `packages/remedi-data/remedi_data/preparation/structures/sources/`. `scripts/dataset_creation/prepare_structures.py` runs one from a yaml config (one `kind` per source) and writes the dataset directory. SMILES-only benchmarks are prepared as bundles (a table without structures) and turned into datasets by `scripts/dataset_creation/build_datasets.py`, which generates the conformers. MACE descriptors are computed during training, not stored.

## Running Pretraining
1. Write a training config whose `data` section names a mixture of datasets and selections, next to an architecture config (examples in `configs/training/mixture_smoke/`).
2. Submit it to DAIS: `uv run python scripts/submit_job.py <training_config.yaml> --time 06:00:00`. Each config is frozen into its training directory and runs as one `scripts/pretrain.slurm` job on an H200 or B200. To run in the current shell instead: `uv run python scripts/run_online_embedding_denoising_pretraining.py --training_config <training_config.yaml>`.

Training reads structures through `TrainingMoleculeDataset` (`remedi/training/data/training_dataset.py`): each dataloader worker opens its own `StructureFile` on `structures.atp` and reads every sample from disk when it is asked for.


## Embedding a dataset

Use the calculator above with a prepared REM3DI dataset.

```python
from remedi_data.dataset import Dataset

dataset = Dataset.open(dataset_path)
descriptors = calculator.embed_dataset(dataset)  # (structures, descriptor length)
```

To score an exported model on the benchmark panel, use `scripts/evaluation/embed_and_evaluate.py`; to analyse its descriptor space on tmQM (`configs/evaluation/descriptor_analysis/`), use `scripts/evaluation/run_descriptor_analysis.py`.

## Citation

If you use parts of this code in your work, please cite our paper
(<a href="https://arxiv.org/abs/2607.19977" target="_blank">arXiv</a>), first released at the NeurIPS 2025 Workshop on Symmetry and Geometry in Neural Representations. Arxiv:

<!-- > Wedig, S., Burton, F., Elijošius, R., Schran, C., & Schaaf, L. L. (2026). Rem3Di: Learning smooth, chiral 3D molecular descriptors from atomistic foundation models. arXiv preprint arXiv:2607.19977. -->

```bibtex
@article{wedig2026rem3di,
  title={REM3DI: Learning smooth, chiral 3D molecular representations from equivariant atomistic foundation models},
  author={Wedig, Steffen and Elijo{\v{s}}ius, Rokas and Schran, Christoph and Schaaf, Lars Leon},
  journal={arXiv preprint arXiv:2607.19977},
  year={2026},
  note={Previously released in 2025 at the NeurIPS 2025 Workshop on Symmetry and Geometry in Neural Representations}
}
```
