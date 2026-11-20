"""Statistics over stored predictions (step 10b, ``BENCHMARK_DATA_FORMAT.md`` §7.8).

The paired bootstrap over a benchmark's shared test fold: every (descriptor,
learner) arm is scored on the same replicates, every pair of arms is compared
per dataset with Benjamini-Hochberg over datasets, and a Wilcoxon signed-rank
test summarises each pair across datasets. Entry point:
:func:`run_comparison` with a :class:`ComparisonConfig`.
"""

from remedi_eval.aggregate.bootstrap import (
    DatasetBootstrap,
    PairedComparison,
    bootstrap_dataset,
    compare_arms,
)
from remedi_eval.aggregate.collect import Arm, collect_predictions
from remedi_eval.aggregate.comparison import ComparisonResult, run_comparison
from remedi_eval.aggregate.config import (
    ArmConfig,
    BootstrapConfig,
    ComparisonConfig,
    ResamplingUnit,
)

__all__ = [
    "Arm",
    "ArmConfig",
    "BootstrapConfig",
    "ComparisonConfig",
    "ComparisonResult",
    "DatasetBootstrap",
    "PairedComparison",
    "ResamplingUnit",
    "bootstrap_dataset",
    "collect_predictions",
    "compare_arms",
    "run_comparison",
]
