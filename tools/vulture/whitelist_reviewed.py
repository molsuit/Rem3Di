# Reviewed vulture whitelist: names vulture reports as unused that are kept on purpose.
# Every entry says why. Vulture only needs the names to appear here; this file is
# never imported or executed (excluded from ruff and ty). Bare `_.name` entries mark the
# name as used everywhere, so keep them few. Pydantic field and enum member definitions
# need no entry: run_vulture.py drops exactly those findings.
# ruff: noqa
# fmt: off

# --- Attribute assignments on objects vulture cannot see into ---------------------------------
# RDKit EmbedParameters / ETKDG properties, set on C++ objects and read by RDKit.
_.numThreads
_.maxIterations
_.useSmallRingTorsions
_.useExpTorsionAnglePrefs
_.enforceChirality
_.randomSeed
# torch._dynamo.config option, read by torch.
_.cache_size_limit

# --- Language and library hooks called by name ------------------------------------------------
# torch.library fake (meta) kernel, registered by decorator and called by torch.compile.
_pair_channel_matmul_fake  # model/pair_linear.py
# nn.Module submodule of a test model, reached through named_parameters (test_optimization.py).
_.pair_projection
# Module-level test marks, read by pytest from the module's namespace.
pytestmark

# --- Record fields written for the reports, read by humans and serialization --------------------
# VerifyReport (pydantic) field set on the instance in remedi_data/format/verify.py and
# written to verify/<dataset>.yaml by VerifyDatasetTask.
_.elapsed_seconds
# Dataclass fields of the ChiralCat preparer's audit records and Sample.
_.stereo_audit
_.old_smiles
_.old_min_distance
_.new_min_distance
_.atom_a
_.atom_b
_.pair_distance_matrix
# Pydantic Annotated type alias used in field annotations (configuration/config_utils.py).
NumpyArrayType

# --- Model and training code kept for future work (user 2026-11-01) -----------------------------
# No caller on any branch today; alternatives and earlier research code that may come back.
MolecularDifferenceRegressor  # model/molecule_difference_regressor.py
FusedMultiHeadRegression  # model/regression_models.py
chiral_difference_loss  # training/regression_training.py, enantiomer-difference losses (CMRT work)
direct_difference_loss
BaseMultitaskLoss
DynamicallyWeighedMultitaskLoss
ChiralDifferenceLoss
cosine_matrix  # training/training_utils.py
get_pseudoscalars_indices
pretraining_padded_collate_fn  # training/data/sample.py
paired_sample_collate_fn

# --- Latent-space analysis helpers kept for future analyses -------------------------------------
write_report  # remedi/latent_evaluation/mace_invariant_stats.py

# --- Called by cuequivariance, not by name in this repository ---------------------------------
_.__lt__  # model/featurizer/layers.py E3nnOrderedO3: cue sorts irreps with it
_.iterator  # model/featurizer/layers.py E3nnOrderedO3: cue enumerates irreps with it
