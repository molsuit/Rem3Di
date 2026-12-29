# Reproducing the supervised Rem3Di results on DAIS

The December archive and the manuscript need separate checks. The archived
37-dataset panel ran five splits with the drug_like_1m_per_atom_256 configuration.
That training run lists PCQM4Mv2 diverse_1m and GEOM-drugs top-one conformers.
The manuscript describes a 12-task ablation with GEOM-drugs alone. Its main
benchmark table reports three seeds and AUROC for classification. The current
CYP2D6 substrate metric is AUPRC. Until the figure input files are identified,
these runs cannot establish whether the published normalized 0.62 is reproduced.

## CYP2D6 substrate

The archived random encoder job 1117567 used revision 1c9d472. Job 1232101
repeats that protocol on the branch built from 25b45bd. Both use a frozen
MACE featurizer, the stored preprocessors and a reinitialised Rem3Di encoder.
The model seed is 0 and the fit seeds are 0 through 4. Each split uses the
same 133 test molecules. The five scores therefore share a test set.

The stored validation and test structure identifiers, fold membership, structure
hash, descriptor identity and seeds agree on all five splits. The table predates
both runs. No change was found to supervised losses, AUPRC scoring, learning
rates, sampler seeding or the model computation used here. The newer runner
supports extra covariates and sharding, neither of which changes the inputs in
this panel.

Job 1232182 repeated split 4 in isolation on the original H200 and selected
epoch 2 with validation loss 0.485725, matching the archive. The B200 selected
epoch 4 with validation loss 0.436694. Both jobs used the same driver version.
The H200 score matched exactly even though individual prediction values were
not bitwise identical.

## Diagnostic runs

Jobs 1232191 and 1232192 repeat all five splits using the same checkout and
configuration on H200 and B200 respectively. The comparison uses the validation
loss to select the epoch in every fit. These diagnostic runs do not replace
any scheduled results.

For comparison, the archived pretrained model (1117568, B200) scored 0.6567
mean AUPRC. Subtracting the archived random encoder score of 0.5142 yields
0.1426, whereas the fresh B200 random encoder score of 0.6070 yields 0.0497.
These are descriptive differences on one endpoint, without independent test
sets. The DeepSet pilot on this endpoint (B200) reached 0.6650. This result
alone cannot establish that all large supervised models overfit.

The broader panel also shows differences on the same GPU model. On BBB_Martins,
split 5 changed from 0.8756 to 0.8965 AUROC on H200. GPU type cannot account
for every difference. The precise numerical source has not been isolated.
Use paired devices and repeated initializations within the same split to
estimate variation, keeping the held-out test fold fixed.

Run the following command on DAIS to compare archived validation and test
predictions against the repeat. Job 1232206 runs it when 1232101 terminates.

    uv run --no-sync python packages/remedi/remedi/finetuning/repeat_predictions.py \
        eval_runs/supervised_controls /dais/fs/scratch/wedigs/remedi/finetune_runs/panel

The output repeat_predictions.csv groups by dataset, split and training seed.
Prediction differences retain task-specific units, so compare them within
tasks. The script uses campaign-specific Slurm log names.

## Paired AUPRC results

Both diagnostic jobs completed. At the reported precision every H200 score
reproduced the archive and every B200 score reproduced the fresh panel run.

| Split | Fit seed | H200 | B200 | B200 minus H200 |
|---|---:|---:|---:|---:|
| 1 | 0 | 0.61133 | 0.61603 | +0.00469 |
| 2 | 1 | 0.48556 | 0.62993 | +0.14437 |
| 3 | 2 | 0.46411 | 0.58635 | +0.12224 |
| 4 | 3 | 0.47492 | 0.65344 | +0.17852 |
| 5 | 4 | 0.53484 | 0.54927 | +0.01444 |
| Mean | | 0.51415 | 0.60700 | +0.09285 |

This reproduces the observed shift with the same code on both devices.
It provides evidence of hardware sensitivity for this task. It does not show
that a particular GPU generally improves learning.
