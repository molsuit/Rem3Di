---
pretty_name: Transition-metal complex property benchmarks
task_categories:
- tabular-regression
tags:
- chemistry
- transition-metal-complexes
- catalysis
- photophysics
- 3d-structures
size_categories:
- 1K<n<10K
configs:
- config_name: tmc_polymerization
  data_files: tmc_polymerization/table.parquet
- config_name: ir_luminescence
  data_files: ir_luminescence/table.parquet
- config_name: tmc_polymerization_splits
  data_files: tmc_polymerization/splits.parquet
- config_name: ir_luminescence_splits
  data_files: ir_luminescence/splits.parquet
---

# Transition-metal complex property benchmarks

Two experimental property datasets of transition-metal complexes, each with curated
labels, a relaxed three-dimensional structure per complex, and fixed cross-validation
splits.

| Configuration | Complexes | Targets | Source |
|---|---|---|---|
| `tmc_polymerization` | 849 Cr, Fe, Co and Ni precatalysts | ethylene polymerisation activity | Meraz et al., J. Comput. Chem. 2024, [10.1002/jcc.27291](https://doi.org/10.1002/jcc.27291) |
| `ir_luminescence` | 1,259 complexes [Ir(C^N)2(L^X)] | emission maximum, photoluminescence quantum yield, excited-state lifetime | IrLumDB: Tatarin et al., J. Mater. Chem. C 2025, [10.1039/D5TC00305A](https://doi.org/10.1039/D5TC00305A); data record [10.5281/zenodo.13987455](https://doi.org/10.5281/zenodo.13987455) |

The labels are taken from these sources. Please cite them, and the Rem3Di paper that
introduces the benchmarks, when you use the data (see [Citation](#citation)).

## Files

Each configuration is a directory with the same files:

| File | Content |
|---|---|
| `table.parquet` | One row per complex: labels, covariates and group columns |
| `splits.parquet` | The cross-validation splits: one row per complex and fold with its role |
| `structures.extxyz` | The benchmark structure of every complex (lowest-energy intact conformer) |
| `excluded.csv` | Complexes of the source that are not in the benchmark, with the reason |

This directory is an intermediate archive. Download the current benchmarks
from [polymerization](https://huggingface.co/datasets/steffen-wedig/rem3di-tmc-polymerization)
and [iridium luminescence](https://huggingface.co/datasets/steffen-wedig/rem3di-ir-luminescence).
Both releases include coordinates in the structure table and separate XYZ files.

```python
from datasets import load_dataset

table = load_dataset("steffen-wedig/rem3di-ir-luminescence", split="structures")
```

## Use with Rem3Di

`remedi/<configuration>/` holds each benchmark as a Rem3Di dataset directory
(`dataset.yaml`, `table.parquet` with the splits as 45 columns
`split__<family>__r<repeat>f<fold>`, `structures.atp`, `provenance.yaml`). It holds the
same complexes, labels, structures and splits as the files above, in the layout the
REM3DI evaluation framework reads. Run the following command from a REM3DI checkout
to download and verify both releases.

```bash
uv run --package remedi-data --no-default-groups python scripts/dataset_creation/fetch_release_datasets.py \
    --output benchmarks --datasets tmc_polymerization ir_luminescence
```

Set `eval_root` in the evaluation or fine-tuning configuration to the printed
path of the `benchmarks` directory.

## Labels and covariates

### `tmc_polymerization`

- `activity`: activity at the reported optimal conditions of the complex, in
  10^7 g mol^-1 h^-1. We model `log10(activity)`.
- Reaction conditions: `co_catalyst`, `aluminium_to_metal_ratio`, `temperature_celsius`,
  `pressure_atm`, `time_minutes`. The activity of each complex is reported at its own
  conditions, so a model should receive them as input.
- `scheme_id` (29 ligand families), `category`, `metal`, and `condition_group` (family
  and conditions).

### `ir_luminescence`

- `emission_wavelength_nm` (1,259 complexes), `quantum_yield` (1,165) and
  `log10_lifetime_microseconds` (1,042). A missing value is a missing label.
- `solvent`: the one solvent all three labels of the complex were measured in
  (dichloromethane for 819 complexes).
- `cyclometalating_ligands`, `ancillary_ligand` (SMILES), `first_doi` (source article).
- `binding_mode_ranked`, `binding_mode_uncertain`, `binding_mode_gap_ev`: complexes
  whose ancillary-ligand binding mode was chosen by energy, and how clear the choice was.
- `atmosphere_not_stated`: the source does not say whether the solution was deaerated.

## Splits

`splits.parquet` has one row per complex and fold, with the columns `complex_id`,
`split_family`, `repeat` (0-2), `fold` (0-4) and `role` (`train`, `valid` or `test`).
Each split family is three repeats of five-fold cross-validation; within a repeat every
complex is in the test set of exactly one fold, and 15 % of the training folds are held
out for validation.

```python
import pandas as pd

table = pd.read_parquet("ir_luminescence/table.parquet")
splits = pd.read_parquet("ir_luminescence/splits.parquet")
fold = splits.query(
    "split_family == 'unseen_ancillary_ligand' and repeat == 0 and fold == 0"
)
train = table[table.complex_id.isin(fold[fold.role == "train"].complex_id)]
test = table[table.complex_id.isin(fold[fold.role == "test"].complex_id)]
```

| Configuration | Split families |
|---|---|
| `tmc_polymerization` | `within_family` (stratified by ligand family), `unseen_family` (whole families held out), `random` |
| `ir_luminescence` | `random`, `unseen_ancillary_ligand`, `unseen_article` |

## Curation

**Polymerisation.** The source tabulates conditions and activities for 1,056 complexes
and gives the structures as 35 scheme drawings. The substituent tables of the drawings
were transcribed with a vision-language model, checked against the activity tables, and
every complex was built from a hand-written specification of its ligand family and
verified against an independent reading of the drawings. 205 entries were excluded
because their structure or label could not be established unambiguously (multinuclear
complexes, contradictory or ambiguous drawings, suspected errors in the source); two
further complexes gave no structure.

**Iridium luminescence.** IrLumDB lists 1,454 measurements of 1,272 complexes.
Fluorescence measurements were discarded, as were quantum yields and lifetimes measured
in air-saturated solution or in films. Each complex was assigned one solvent, and
repeated values were replaced by their median. Thirteen complexes were excluded.

**Structures.** All coordination polyhedra and donor arrangements of a complex were
enumerated, embedded by distance geometry, and relaxed with the MACE-POLAR-1-M
potential to a maximum force of 0.05 eV/Å. The structure of a complex is its
lowest-energy conformer whose ligand connectivity and metal-donor bonds survived the
relaxation.

## Limitations

- The structures are relaxed with a machine-learned potential, not with density
  functional theory, and are not experimental geometries.
- The spin states of the polymerisation catalysts are nominal high-spin assignments
  and were not checked against the literature for each complex.
- The polymerisation activities were measured at different reaction conditions and in
  different studies; most of their variance lies between ligand families and conditions.
- Quantum yields of the same iridium complex in the same solvent differ between articles
  by a median of 0.07, lifetimes by 0.15 log units.
- No model in our evaluation predicts the activity of polymerisation catalysts from
  ligand families that are held out of training.

## Citation

The benchmarks (curation, structures and splits) are introduced in the Rem3Di paper:

```bibtex
@article{Wedig2026Rem3Di,
  author  = {Wedig, Steffen and Burton, Felix and Elijo\v{s}ius, Rokas and Schran, Christoph and Schaaf, Lars L.},
  title   = {{Rem3Di}: Learning smooth, chiral {3D} molecular descriptors from atomistic foundation models},
  journal = {arXiv preprint arXiv:2607.19977},
  year    = {2026},
  doi     = {10.48550/arXiv.2607.19977}
}
```

Source of the polymerisation activities and reaction conditions (`tmc_polymerization`):

```bibtex
@article{Meraz2024,
  author  = {Meraz, Md Mostakim and Yang, Wenhong and Yang, Weisheng and Sun, Wen-Hua},
  title   = {Predicting the catalytic activities of transition metal ({Cr}, {Fe}, {Co}, {Ni}) complexes towards ethylene polymerization by machine learning},
  journal = {Journal of Computational Chemistry},
  year    = {2024},
  volume  = {45},
  number  = {11},
  pages   = {798--803},
  doi     = {10.1002/jcc.27291}
}
```

Source of the luminescence measurements (`ir_luminescence`, IrLumDB):

```bibtex
@article{Tatarin2025,
  author  = {Tatarin, S. V. and Krasnov, L. V. and Nykhrikova, E. V. and Minin, M. M. and Smirnov, D. E. and Churakov, A. V. and Bezzubov, S. I.},
  title   = {Towards accelerating the discovery of efficient iridium({III}) emitters using a novel database and machine learning based only on structural formulas},
  journal = {Journal of Materials Chemistry C},
  year    = {2025},
  volume  = {13},
  pages   = {8217},
  doi     = {10.1039/D5TC00305A}
}
```
