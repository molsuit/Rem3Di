# Supervised aggregation controls

Run these three manifests through scripts/finetuning/submit_finetune.py from the DAIS
checkout. Keep the output roots separate from the archived panel. Each job fits all
five splits of one dataset. The frozen MACE featurizer runs on each batch, so no
molecular cache or training of the featurizer is required.

DeepSet and MolecularRepresentationMLP use raw selected MACE invariants. Neither
uses the Rem3Di pair encoder, geometric features or denoising weights for prediction.
The model width sets the first linear and SiLU layer. The head specifies the
second hidden layer. Dropout follows pooling and the first transformation, then
the second activation. For a single target both controls train 4,653,451 parameters.
The reinitialised Rem3Di run retains the archived preprocessing and statistics.

After the jobs finish, run from the project root

    uv run --no-sync python packages/remedi/remedi/finetuning/audit_controls.py \
        eval_runs/supervised_controls /dais/fs/scratch/wedigs/remedi/finetune_runs/panel

The audit writes paired_scores.csv and learning_curves.csv. A nonzero exit
flags incomplete or inconsistent comparisons. Inspect repeat_difference in the
native metric before interpreting the original results. Training loss is a
batch average with dropout, validation loss is label weighted in evaluation
mode. Inspect changes within each curve and the number of labels per fit.
Validation deterioration after the chosen minimum is expected under early
stopping and alone does not establish overfitting.

Figure 6 uses a subset and relative normalization. Its exact task mapping has
not been located here. Verify that mapping and the training run provenance
before reporting aggregate scores. The archived full panel references the
drug_like_1m checkpoint, while the manuscript mentions GEOM-drugs alone.

## DAIS campaign

The repeat uses job 1232101. The two Bioavailability_Ma pilots (1232114)
are part of the panel and excluded from the remaining 72 tasks (1232120).
Job 1232181 audits all three arms after the arrays terminate. Check the
Slurm status as well as the CSV files. The audit can also run on partial data.

The archived repeat reference ran at 1c9d472 on a mixture of H200 and B200
devices. The current rerun also uses both devices. All five Bioavailability_Ma
AUROCs matched, but CYP2D6 substrate split 4 changed from 0.474919 on H200 to
0.653441 on B200 with early stopping selecting different epochs. Job 1232182
repeats that split on H200 under h200_check for diagnosis only. Keep the
originally scheduled scores in the panel regardless of this check.
