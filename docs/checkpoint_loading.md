# REM3DI checkpoints

Download the [REM3DI checkpoints](https://huggingface.co/steffen-wedig/rem3di)
from the root of your checkout. The Hugging Face CLI preserves the directory
layout used by the evaluation and fine-tuning presets.

```bash
hf download steffen-wedig/rem3di --local-dir models/rem3di
```

| Directory | Intended use |
|---|---|
| `models/rem3di/drug-like` | Drug-like molecules |
| `models/rem3di/tmc` | Transition metal complexes |

Both checkpoints generate 256-dimensional descriptors. They contain scalar
features only. A supervised prediction head is required for property prediction.
Some research configurations refer to other checkpoints outside this release.

## Inference and fine-tuning

Use the same directory for `RemediCalculator.load(directory, settings)` and
the `model.model_directory` field of a fine-tuning configuration. For example,
the TMC model uses the following settings.

```yaml
model:
  kind: remedi
  name: tmc_tmqm_and_benchmark_conformers
  model_directory: models/rem3di/tmc
  encoder_weights: pretrained
```

Both entry points validate the architecture and weights before constructing
the encoder. Head-only training freezes the encoder. LoRA trains low-rank
adapters, and full fine-tuning also updates the encoder and its preprocessors.
All three strategies keep MACE frozen. Setting `encoder_weights: reinitialised`
draws fresh encoder weights while retaining the two pretrained preprocessors.

Set the dataset, covariate and output paths in a preset for your machine.
When resuming a fit, REM3DI checks the checkpoint and learner identities and
the split seeds against saved predictions. Use a new output directory when
changing checkpoints. If an embedding refresh fails, see `embedding_status.yaml`
in the output directory.

## Checkpoint format

Each version 2 checkpoint uses `model.yaml` and `weights.safetensors`.
The YAML field `kind` distinguishes a complete `remedi` encoder from a
standalone `mace_featurizer`. Both store MACE configuration under
`featurizer.config` and weights under the `featurizer.*` tensor names.

For pretraining, set `mace_config.model_path` to either directory. The reader
verifies the entire weights file and loads only the MACE tensors. A standalone
featurizer cannot generate a REM3DI descriptor on its own.

## Export from a training run

Use the following command with a trusted training run and a new output directory.

```bash
uv run python scripts/export_model.py RUN OUTPUT --device cpu
```

If the original MACE directory moved, add `--featurizer-directory PATH` to
point to the same MACE features in a standalone or bundled checkpoint.
The exporter checks the descriptors against the training model on six
molecules. Keep the original run for resuming pretraining. The portable
checkpoint excludes optimizer state, decoder weights and downstream heads.

To export a standalone featurizer from the original MACE model, install
the workspace's `mace` dependency group and run the following command.

```bash
uv run python scripts/export_mace_featurizer.py models/MACE-POLAR-1-M.model models/mace-polar-1-m
```

## Verification

With the development dependencies installed, check both model identities
and exercise frozen, LoRA and full adaptation on CPU. The final command
uses the native iridium dataset downloaded to `benchmarks` as described in
the [README](../README.md#download-the-rem3di-benchmarks).

```bash
REMEDI_MODEL_ROOT=models uv run --no-sync python -m pytest -q tests/integration/test_stored_models.py
REMEDI_RELEASE_MODEL=models/rem3di/drug-like \
  uv run --no-sync python -m pytest -q tests/integration/test_release_checkpoint.py
REMEDI_RELEASE_MODEL=models/rem3di/tmc \
  REMEDI_RELEASE_IR_DATASET=benchmarks/ir_luminescence \
  uv run --no-sync python -m pytest -q tests/integration/test_release_checkpoint.py
```

The adaptation tests compare initial descriptors with inference and perform
one optimizer step. If `models/mace-polar-1-m` is available, the stored-model
tests also compare its MACE tensors with both bundled copies.
