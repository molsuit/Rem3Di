# REM3DI checkpoint loading

## Scope and implementation plan

Use one portable checkpoint for computing descriptors and starting supervised fits. A version 2 folder contains `model.yaml` and `weights.safetensors`. The latter holds frozen MACE feature layers, the atomic and geometric preprocessors and the encoder. Preserve the existing version 2 files and identities. Optimizer state, pretraining decoder weights and downstream prediction heads are outside this interface.

## Canonical checkpoint layout

New standalone MACE and REM3DI exports both contain `model.yaml` and `weights.safetensors`. The top-level `kind` is `mace_featurizer` or `remedi`. The two variants share the `featurizer.config` and `featurizer.identity` fields and the `featurizer.*` tensor names. Only the REM3DI variant provides a descriptor architecture and encoder. The first v2 REM3DI bundles remain readable without a kind field.

Set `mace_config.model_path` to either directory. A MACE-only request verifies the checksum of the entire weights file, then materialises just the MACE tensors with `safe_open`. To regenerate an old standalone export use `uv run python scripts/export_mace_featurizer.py models/MACE-POLAR-1-M.model models/mace-polar-1-m`. This requires the original MACE model. The old standalone PyTorch format has no runtime loader.

The standalone identity covers the MACE configuration and the SafeTensors file digest. A newly built REM3DI checkpoint carries that reference unchanged. The two existing release candidates retain their original identities, which were derived from the previous serialization. Comparing the tensors directly avoids mistaking a change of serialization for a change of weights.

## Inventory before consolidation

All package paths below are relative to `packages/remedi/remedi/` unless stated otherwise.

| Entry point | Where loading or saving happens | Required change |
|---|---|---|
| Inference on ASE structures and benchmark data | `inference/calculator.py`, `inference/exported_model.py`, `inference/__init__.py` | Move the reader below both consumers. Verify one description and load all components together. Keep the calculator responsible for batching and inference mode. |
| MACE construction | `configuration/mace_config.py`, `configuration/architecture_config.py`, `model/featurizer/export_format.py`, `model/featurizer/mace_featurizer.py` | Remove repeated model.yaml detection and reads, the second safetensors open and reverse imports of inference. Pass canonical MACE configuration and weights to the existing builder. |
| Embedding and baseline identities | `embedding/configs.py`, `embedding/writer.py`, `embedding/pipeline.py`, `scripts/evaluation/{embed_and_evaluate,run_descriptor_analysis}.py`, `remedi_eval/descriptors/{embeddings_file,precomputed}.py` | Derive the cache key from the model being used. Keep mean MACE dependent only on its featurizer and layer selection. Stop before evaluation if refreshing embeddings failed. |
| Fine-tuning, frozen, LoRA, reinitialised and matched controls | `scripts/finetuning/run_finetune.py`, `finetuning/{config,model,run}.py`, `model/checkpoint.py`, `remedi_eval/predictions.py` | Eliminate the raw training-run fallback, separate checkpoint identity hash pass and selection by .pth filename. Reinitialise only the encoder on request. Check stored model identities before skipping existing folds. |
| Internal best weights and export | `model/checkpoint.py`, `inference/export.py`, `scripts/{export_model,export_mace_featurizer,run_online_embedding_denoising_pretraining}.py` | Share module mappings. Keep historical raw runs as conversion inputs only. Support both standalone and bundled MACE sources during export. Check numerical parity on the reference set. |
| Training resume and classifier | `training/training_state.py`, `scripts/{revalidate_pretrained_run,train_classifier,featurizer_gpu_checks}.py` | Keep trusted training state and task-specific internal files out of the public reader. Standalone MACE conversion remains an internal pretraining utility. |
| Fitted states | `finetuning/{run,covariates}.py` | Optional saved trainable tensors and statistics do not constitute a complete predictor. Do not treat them as portable encoders. |
| User-facing configuration | `configs/finetuning/` (24 presets), `configs/evaluation/` (34 embedding presets), CLI scripts and all package copies of the root README | Use `model_directory` consistently, with `kind: remedi` for the encoder. Keep the two matched-control kinds independent. Use local portable checkpoint paths and preserve full split order, settings and seed indexing. |
| Tests | `packages/remedi/tests/{inference,finetuning,embedding,model/featurizer,scripts}/`, `tests/support/remedi_testing.py`, `tests/integration/test_{release_checkpoint,stored_models,shipped_configs,job_submission}.py` | Cover corruption, reinitialisation, frozen features, stale caches and actual CPU inference and gradient updates with the drug and median-2 TMC exports. |

External baselines such as Uni-Mol2 use third-party formats and remain independent. Historical experiment snapshots use older paths. Re-export a raw training run before using a new release preset. Never point a release preset at a version 1 export or an optimiser snapshot.

## Implemented loading path

1. Place the drug and median-noise-2 TMC exports in `models/rem3di-drug-256` and `models/rem3di-tmc-256`. Paths in the presets resolve from the project root. Other variants, including median noise 4, must have their own v2 exports. The dataset, covariate and output paths in the benchmark presets still describe the DAIS campaigns. Set these to the local equivalents and choose a new output root for v2.
2. Use `RemediCalculator.load(directory, settings)` for inference. For training, use `model.kind: remedi`, `model.model_directory` and `model.encoder_weights: pretrained` in the YAML. Both entry points call `remedi.model.portable.read_exported_model`. It validates the metadata and file digest, reads the requested tensors and passes the verified MACE configuration and tensors to the existing builder. Building from this snapshot requires no further checkpoint reads.
3. Inference disables gradients. Each supervised fit shares frozen MACE, then trains its own head, optionally with LoRA or full encoder updates. The random encoder control keeps the pretrained preprocessors. The DeepSet and MolecularRepresentationMLP configurations use the same verified checkpoint for the frozen input features.
4. Embedding writes use the identity of the loaded snapshot. A failed refresh records a report and stops the evaluation. A resumed fine-tuning run verifies saved predictions against the checkpoint and learner identities and the split seeds before skipping work. The original DAIS runs use different identities. The historical `scripts/evaluation/december/audit.py` continues to read the old run metadata.
5. For a trusted internal training run, run `uv run python scripts/export_model.py RUN OUTPUT --device cpu`. The conversion input may use a standalone MACE export or a v2 bundle. To relocate the source, pass `--featurizer-directory PATH` at conversion. Conversion tests the resulting descriptors on six molecules.

## Verification

The stored-model test pins both model identities and their shared MACE identity. Set `REMEDI_MODEL_ROOT` to require both exports. Run each real model test in a separate process. The optional `REMEDI_RELEASE_REFERENCE` file is a NumPy matrix captured from the corresponding original training run on exactly the same structures, in order.

```bash
REMEDI_MODEL_ROOT=models uv run --no-sync python -m pytest -q tests/integration/test_stored_models.py
REMEDI_RELEASE_MODEL=models/rem3di-drug-256 \
  uv run --no-sync python -m pytest -q tests/integration/test_release_checkpoint.py
REMEDI_RELEASE_MODEL=models/rem3di-tmc-256 \
  REMEDI_RELEASE_IR_DATASET=benchmark_data/datasets/ir_luminescence \
  uv run --no-sync python -m pytest -q tests/integration/test_release_checkpoint.py
```

Local checks compared the 256-dimensional CPU descriptors with independent DAIS references on acetamide and benzene for the drug model and two neutral iridium complexes for TMC. All three initial supervised descriptors per model agreed with inference within absolute and relative tolerances of 1e-5. A single optimisation step verified which parameters updated and that MACE remained frozen. This checks checkpoint interchange and gradient flow. It does not reproduce full benchmark scores.

The workspace development group installs `molecular-mpnn` from the same Git revision as the optional graph baseline extra. Set `CUDA_VISIBLE_DEVICES=""` when running the CPU test suite on a GPU host. The graph baseline auto-selects CUDA when visible, and its exact repeated-prediction comparisons can then differ by floating-point rounding even with a fixed seed. The multiprocessing tests require interprocess communication.
