# REM3DI (Representation Learning for Molecules using 3D Information)

<div align="center">
  <b>Learning smooth, chiral 3D molecular descriptors from atomistic foundation models</b>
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


REM3DI (read as “remedy”) maps a molecular conformer to a fixed-length
descriptor for property prediction and similarity search.

## Documentation

📖 Full usage docs (installation, quickstart, evaluating models, training
downstream heads, training from scratch, and concepts) are online at
**<https://molsuit.github.io/Rem3Di/>**.



## Setup

The examples below use Python 3.12 or later and [uv](https://docs.astral.sh/uv/).
Run these commands from the repository root to install the code in this checkout
and activate its environment.

```bash
uv sync --package remedi
source .venv/bin/activate
```

For CUDA kernels, add `--extra cuda` to the sync command. See the
[installation docs](https://molsuit.github.io/Rem3Di/) for other options.

## Using a pretrained REM3DI checkpoint

Download both checkpoints from [Hugging Face](https://huggingface.co/steffen-wedig/rem3di).
For private repositories, run `hf auth login` with an account that has access.

```bash
hf download steffen-wedig/rem3di --local-dir models/rem3di
```

| Molecular domain | Directory for inference and fine-tuning |
|---|---|
| Drug-like molecules | `models/rem3di/drug-like` |
| Transition metal complexes | `models/rem3di/tmc` |

Each directory contains `model.yaml` and `weights.safetensors`, including
the frozen MACE feature layers, preprocessors and encoder. No separate MACE
download is needed. Both checkpoints use scalar features and cannot distinguish
mirror images. The [drug-like](https://huggingface.co/steffen-wedig/rem3di/blob/main/drug-like/LICENSE-ASL.md)
and [TMC](https://huggingface.co/steffen-wedig/rem3di/blob/main/tmc/LICENSE-ASL.md)
checkpoints are distributed under the Academic Software Licence.

This example computes a 256-dimensional descriptor for benzene on CPU.

```python
from pathlib import Path

from ase.build import molecule
from remedi.inference import InferenceSettings, RemediCalculator

settings = InferenceSettings(device="cpu", compile=False, loader_workers=0)
calculator = RemediCalculator.load(Path("models/rem3di/drug-like"), settings)
descriptors = calculator.embed_atoms([molecule("C6H6")])
```

For supervised training, use this block in a fine-tuning preset.

```yaml
model:
  kind: remedi
  name: drug_like_1m_per_atom_256
  model_directory: models/rem3di/drug-like
  encoder_weights: pretrained
```

Choose head-only training, LoRA or full fine-tuning under `adaptation`.
All three keep MACE frozen. To repeat the random encoder control, set
`encoder_weights: reinitialised`. This retains the pretrained preprocessors.
The `deep_set` and `molecular_representation_mlp` controls also take a
`model_directory`. Before running a preset, set the dataset, covariate and
output paths for your machine. Use a fresh output directory when changing
checkpoints. See the [checkpoint guide](docs/checkpoint_loading.md) for
verification and export instructions.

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

Download [QM9-OR, ChiralCat, TMC polymerization and iridium luminescence](https://huggingface.co/collections/steffen-wedig/rem3di-benchmarks-6b37c5f7427587d5a412b971)
with their structures, labels and splits. Selecting `remedi-data` lets you
download the benchmarks without installing the training stack.

```bash
uv run --package remedi-data python scripts/dataset_creation/fetch_release_datasets.py --output benchmarks
```

If you already activated the environment from Setup, you can run the
same Python command without the `uv run --package remedi-data` prefix.
Append `--datasets tmc_polymerization ir_luminescence` to fetch only the two
metal complex benchmarks. The other dataset names are `qm9or` and `chiralcat`.
Use the printed `eval_root` for evaluation or fine-tuning. The downloader
checks each pinned release before installing it and verifies existing files
offline. If verification fails, use a fresh output directory to keep the
original files intact.

The native `structures.atp` files use [LeMaterial’s Atompack format](https://huggingface.co/datasets/LeMaterial/Atompack).
Each record contains the atomic numbers and Cartesian coordinates for the
corresponding row in `table.parquet`. The Hub also offers coordinates in
Parquet and extended XYZ files.

## Raw training data

The scripts in `scripts/dataset_download` take the destination directory as
their first argument. For example, download GEOM-Drugs with the following commands.

```bash
mkdir raw_datasets
bash scripts/dataset_download/download_geomdrugs.sh ./raw_datasets
```

## Preparing a training dataset

Run `scripts/dataset_creation/prepare_structures.py` to prepare a corpus and
`scripts/dataset_creation/select_structures.py` to select subsets. See
`configs/training/mixture_smoke/` for examples of how to combine them.


### Native dataset format

| File | Contents |
|---|---|
| `dataset.yaml` | Schema, labels and evaluation settings |
| `table.parquet` | One row per structure with identifiers, charge, multiplicity and any available SMILES, labels and split assignments |
| `structures.atp` | One Atompack record per row with Cartesian coordinates (`float32`) and atomic numbers (`uint8`) |
| `provenance.yaml` | Preparation details and checksums |

For SMILES-only benchmarks, `scripts/dataset_creation/build_datasets.py`
generates conformers from the prepared table. REM3DI computes MACE features
during training.

## Running pretraining

Place the training configuration next to the architecture configuration.
Set the input and output paths, then run pretraining from the repository root.

```bash
uv run python scripts/run_online_embedding_denoising_pretraining.py --training_config <training_config.yaml>
```

Training reads structures through `TrainingMoleculeDataset` (`remedi/training/data/training_dataset.py`): each dataloader worker opens its own `StructureFile` on `structures.atp` and reads every sample from disk when it is asked for.


## Embedding a dataset

Use the calculator above with a prepared REM3DI dataset.

```python
from remedi_data.dataset import Dataset

calculator = RemediCalculator.load(Path("models/rem3di/tmc"), settings)
dataset = Dataset.open(Path("benchmarks/ir_luminescence"))
descriptors = calculator.embed_dataset(dataset)  # (structures, descriptor length)
```

Use `scripts/evaluation/embed_and_evaluate.py` to score an exported model on
the benchmark panel. For descriptor analysis on tmQM, see
`scripts/evaluation/run_descriptor_analysis.py` and the examples under
`configs/evaluation/descriptor_analysis/`.

## Citation

If you use REM3DI in your work, please cite [our paper](https://arxiv.org/abs/2607.19977).

```bibtex
@article{wedig2026rem3di,
  title={{REM3DI}: Learning smooth, chiral {3D} molecular descriptors from atomistic foundation models},
  author={Wedig, Steffen and Burton, Felix and Elijo{\v{s}}ius, Rokas and Schran, Christoph and Schaaf, Lars L.},
  journal={arXiv preprint arXiv:2607.19977},
  year={2026},
  note={Previously released in 2025 at the NeurIPS 2025 Workshop on Symmetry and Geometry in Neural Representations}
}
```
