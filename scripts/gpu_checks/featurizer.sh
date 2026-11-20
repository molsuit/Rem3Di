#!/usr/bin/env bash
# GPU checks of the MACE featurizer against a baseline revision, on any machine with
# one CUDA GPU; no SLURM. Run it from anywhere; it works in the repository root given
# by --repo (default: the checkout this script is in).
#
#   0. Export: MACE-POLAR-1-M as a remedi featurizer (scripts/export_mace_featurizer.py,
#      needs the mace group), unless --featurizer names an export.
#   1. GPU tests: the featurizer tests incl. cuequivariance's kernels + torch.compile on
#      CUDA and MACE-POLAR-1-M exactness (test_mace_featurizer.py,
#      test_assembled_model.py, test_featurizer_gpu_checks.py).
#   2. Benchmark: MACE-POLAR-1-M node features per ~5250-atom batch, float32 +
#      cuequivariance's kernels, small (PCQM4Mv2) and large (GEOM-drugs, 60-120 atoms)
#      molecule batches, eager and compiled: ms, first call (compilation) s, peak
#      memory, graphs. Compiled once per compute layout (mul_ir, ir_mul: the layout
#      benchmark). The same for the baseline revision (--baseline), whose remedi
#      package and scripts are exported with `git archive` and run in this environment
#      (PYTHONPATH), on the same batches: the summary gives the time ratio and the
#      largest feature difference to the baseline.
#   3. Profile: scripts/profile_pretraining_step.py --compile on the drug_like_1m
#      configuration (the paths below), with this revision's remedi and with the
#      baseline's: step time and the featurizer's share of a training step.
#   4. Pretraining smoke run, compile off, 400 training and 20 validation batches
#      (configs/training/drug_like_small with the paths below): throughput windows
#      and the recompiles logged.
#   Then a summary. Every step runs even if an earlier one failed.
#
# Options (each defaults to the environment variable named in brackets, then to the
# DAIS path):
#   --repo DIR          repository root                     [REPO_ROOT]
#   --baseline REV      the revision to compare with        [BASELINE, 3508e5c]
#   --model_path FILE   MACE-POLAR-1-M.model                [MACE_POLAR_MODEL_PATH]
#   --featurizer DIR    its exported featurizer             [MACE_POLAR_FEATURIZER_PATH,
#                       default: exported to <output_dir>/featurizer]
#   --pcqm4mv2 DIR      pretraining dataset pcqm4mv2        [PCQM4MV2_PATH]
#                       (table.parquet, structures.atp, selections/diverse_100k and
#                       selections/diverse_1m)
#   --geom_drugs DIR    pretraining dataset geom_drugs      [GEOM_DRUGS_PATH]
#                       (table.parquet, structures.atp, selections/top1)
#   --output_dir DIR    benchmark files, configs, profiles, runs, logs
#                       [OUTPUT_DIR, default ${TMPDIR:-/tmp}/featurizer_gpu_checks/<time>]
#   --num_workers N     data-loader workers of the profile and smoke run [NUM_WORKERS, 12]
#   --stage_directory DIR  copy the datasets there first (node-local disk) [STAGE_DIRECTORY]
#   --skip STEPS        comma list of tests,benchmark,profile,smoke to skip
# Environment:
#   UV_RUN              how to run Python (default "uv run"; on DAIS's shared venv use
#                       UV_PROJECT_ENVIRONMENT=... UV_RUN="uv run --no-sync")
#   SMOKE_EPOCHS        epochs of the smoke run (default 1; more on small stand-in
#                       data from make_test_datasets.py, to reach 400 batches)
#   CXX                 a C++ compiler >= gcc 10 for torch inductor's CPU code, if the
#                       system one is older
# The MACE-OFF23 medium tests read ~/.cache/mace/MACE-OFF23_medium.model; it is
# downloaded first if missing (they are skipped if that fails).
#
# Example:
#   bash scripts/gpu_checks/featurizer.sh --repo ~/Rem3Di --baseline 3508e5c \
#       --model_path ~/models/MACE-POLAR-1-M.model \
#       --pcqm4mv2 /data/remedi/pretraining/pcqm4mv2 --geom_drugs /data/remedi/pretraining/geom_drugs
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BASELINE="${BASELINE:-3508e5c}"
MODEL_PATH="${MACE_POLAR_MODEL_PATH:-/dais/u/wedigs/graph_electrostatics/MACE-POLAR-1-M.model}"
FEATURIZER="${MACE_POLAR_FEATURIZER_PATH:-}"
PCQM4MV2="${PCQM4MV2_PATH:-/dais/fs/scratch/wedigs/remedi/pretraining/pcqm4mv2}"
GEOM_DRUGS="${GEOM_DRUGS_PATH:-/dais/fs/scratch/wedigs/remedi/pretraining/geom_drugs}"
OUTPUT_DIR="${OUTPUT_DIR:-${TMPDIR:-/tmp}/featurizer_gpu_checks/$(date +%Y%m%d_%H%M%S)}"
NUM_WORKERS="${NUM_WORKERS:-12}"
STAGE_DIRECTORY="${STAGE_DIRECTORY:-}"
SKIP=""
UV_RUN="${UV_RUN:-uv run}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --repo) REPO_ROOT="$2"; shift 2 ;;
        --baseline) BASELINE="$2"; shift 2 ;;
        --model_path) MODEL_PATH="$2"; shift 2 ;;
        --featurizer) FEATURIZER="$2"; shift 2 ;;
        --pcqm4mv2) PCQM4MV2="$2"; shift 2 ;;
        --geom_drugs) GEOM_DRUGS="$2"; shift 2 ;;
        --output_dir) OUTPUT_DIR="$2"; shift 2 ;;
        --num_workers) NUM_WORKERS="$2"; shift 2 ;;
        --stage_directory) STAGE_DIRECTORY="$2"; shift 2 ;;
        --skip) SKIP="$2"; shift 2 ;;
        -h|--help) sed -n '2,58p' "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done

for path in "$REPO_ROOT/scripts/featurizer_gpu_checks.py" "$MODEL_PATH" "$PCQM4MV2" "$GEOM_DRUGS"; do
    if [ ! -e "$path" ]; then
        echo "missing: $path (see --help)" >&2
        exit 2
    fi
done
REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"
MODEL_PATH="$(cd "$(dirname "$MODEL_PATH")" && pwd)/$(basename "$MODEL_PATH")"
PCQM4MV2="$(cd "$PCQM4MV2" && pwd)"
GEOM_DRUGS="$(cd "$GEOM_DRUGS" && pwd)"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
cd "$REPO_ROOT"

# The mace-torch model files are full pickles (the export and the reference tests).
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export RUN_POLAR_TESTS=1
export MACE_POLAR_MODEL_PATH="$MODEL_PATH"
read -r -a UV <<< "$UV_RUN"
CHECKS=(scripts/featurizer_gpu_checks.py)
declare -A STATUS

skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
log() { echo "[featurizer_gpu_checks $(date +%H:%M:%S)] $*"; }

log "repository $REPO_ROOT ($(git rev-parse --short HEAD 2>/dev/null || echo 'no git')), baseline $BASELINE"
log "output $OUTPUT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
"${UV[@]}" python -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; print('torch', torch.__version__, torch.cuda.get_device_name())" \
    || { echo "PyTorch sees no CUDA device" >&2; exit 1; }

# ---------------------------------------------------------------- 0. export
if [ -z "$FEATURIZER" ]; then
    FEATURIZER="$OUTPUT_DIR/featurizer"
    log "0/4 exporting $MODEL_PATH to $FEATURIZER"
    "${UV[@]}" python scripts/export_mace_featurizer.py "$MODEL_PATH" "$FEATURIZER" \
        > "$OUTPUT_DIR/export.log" 2>&1 || { tail -20 "$OUTPUT_DIR/export.log"; exit 1; }
    tail -1 "$OUTPUT_DIR/export.log"
fi
FEATURIZER="$(cd "$FEATURIZER" && pwd)"
export MACE_POLAR_FEATURIZER_PATH="$FEATURIZER"

# The baseline's remedi package and scripts, run in this environment: its directory
# goes first on PYTHONPATH, before the editable install of this checkout. A baseline
# from before the lift reads the model file, a later one the exported featurizer.
BASELINE_SOURCE="$OUTPUT_DIR/baseline_source"
BASELINE_MODEL="$MODEL_PATH"
if ! skipped benchmark || ! skipped profile; then
    mkdir -p "$BASELINE_SOURCE"
    git archive "$BASELINE" packages/remedi/remedi scripts | tar -x -C "$BASELINE_SOURCE" \
        || { echo "git archive $BASELINE failed" >&2; exit 2; }
    BASELINE_REMEDI="$(PYTHONPATH="$BASELINE_SOURCE/packages/remedi" "${UV[@]}" python -c 'import remedi; print(remedi.__file__)')"
    case "$BASELINE_REMEDI" in
        "$BASELINE_SOURCE"/*) log "baseline remedi: $BASELINE_REMEDI" ;;
        *) echo "the baseline's remedi does not shadow this checkout's ($BASELINE_REMEDI)" >&2; exit 2 ;;
    esac
    if [ -f "$BASELINE_SOURCE/packages/remedi/remedi/model/featurizer/export_format.py" ]; then
        BASELINE_MODEL="$FEATURIZER"
    fi
fi
in_baseline() { PYTHONPATH="$BASELINE_SOURCE/packages/remedi${PYTHONPATH:+:$PYTHONPATH}" "$@"; }

# ---------------------------------------------------------------- 1. GPU tests
if skipped tests; then
    STATUS[tests]="skipped"
else
    if [ ! -e "$HOME/.cache/mace/MACE-OFF23_medium.model" ]; then
        log "downloading MACE-OFF23 medium for the tests"
        "${UV[@]}" python -c "from mace.calculators.foundations_models import mace_off; mace_off(model='medium', device='cpu')" \
            > "$OUTPUT_DIR/mace_off_download.log" 2>&1 \
            || log "download failed: the MACE-OFF tests will be skipped"
    fi
    log "1/4 GPU tests"
    "${UV[@]}" python -m pytest \
        packages/remedi/tests/model/test_mace_featurizer.py \
        packages/remedi/tests/model/test_assembled_model.py \
        packages/remedi/tests/test_featurizer_gpu_checks.py \
        -p no:cacheprovider -W ignore -rs 2>&1 | tee "$OUTPUT_DIR/tests.log"
    TEST_EXIT=${PIPESTATUS[0]}
    TEST_LINE="$(grep -E '(passed|failed|error)' "$OUTPUT_DIR/tests.log" | tail -1 | tr -d '=' | xargs)"
    STATUS[tests]="exit $TEST_EXIT: $TEST_LINE"
fi

# ---------------------------------------------------------------- 2. benchmark
BASELINE_BENCHMARK_DIR="$OUTPUT_DIR/benchmark_baseline"
LAYOUTS=(mul_ir ir_mul)
if skipped benchmark; then
    STATUS[benchmark]="skipped"
else
    log "2/4 benchmark (each mode in its own process)"
    FAILED_MODES=""
    BENCHMARK_DATA=(--pcqm4mv2 "$PCQM4MV2" --geom_drugs "$GEOM_DRUGS")
    for LAYOUT in "${LAYOUTS[@]}"; do
        BENCHMARK_DIR="$OUTPUT_DIR/benchmark_$LAYOUT"
        mkdir -p "$BENCHMARK_DIR"
        MODES=(compiled)
        [ "$LAYOUT" = mul_ir ] && MODES=(eager compiled)
        for MODE in "${MODES[@]}"; do
            log "  $MODE, $LAYOUT"
            "${UV[@]}" python "${CHECKS[@]}" benchmark --mode "$MODE" --layout "$LAYOUT" \
                --model_path "$FEATURIZER" "${BENCHMARK_DATA[@]}" \
                --output_dir "$BENCHMARK_DIR" > "$BENCHMARK_DIR/$MODE.log" 2>&1 \
                || { FAILED_MODES="$FAILED_MODES ${MODE}_$LAYOUT"; tail -20 "$BENCHMARK_DIR/$MODE.log"; }
        done
    done
    # The baseline script's own mode names (neighbor_* before the flat graph).
    mkdir -p "$BASELINE_BENCHMARK_DIR"
    BASELINE_MODES=(eager compiled)
    if grep -q '"neighbor_compiled"' "$BASELINE_SOURCE/scripts/featurizer_gpu_checks.py"; then
        BASELINE_MODES=(neighbor_eager neighbor_compiled)
    fi
    for MODE in "${BASELINE_MODES[@]}"; do
        log "  baseline $MODE"
        in_baseline "${UV[@]}" python "$BASELINE_SOURCE/scripts/featurizer_gpu_checks.py" benchmark \
            --mode "$MODE" --model_path "$BASELINE_MODEL" "${BENCHMARK_DATA[@]}" \
            --output_dir "$BASELINE_BENCHMARK_DIR" > "$BASELINE_BENCHMARK_DIR/$MODE.log" 2>&1 \
            || { FAILED_MODES="$FAILED_MODES baseline_$MODE"; tail -20 "$BASELINE_BENCHMARK_DIR/$MODE.log"; }
    done
    STATUS[benchmark]="${FAILED_MODES:+failed:$FAILED_MODES}"
    STATUS[benchmark]="${STATUS[benchmark]:-ok}"
fi

# ---------------------------------------------------------------- 3. profile
if skipped profile; then
    STATUS[profile]="skipped"
else
    log "3/4 profile of a compiled drug_like_1m training step, this revision and the baseline"
    PROFILE_CONFIG="$("${UV[@]}" python "${CHECKS[@]}" smoke-config --template configs/training/drug_like_1m \
        --model_path "$FEATURIZER" --pcqm4mv2 "$PCQM4MV2" --geom_drugs "$GEOM_DRUGS" \
        --output_base "$OUTPUT_DIR/profile_runs" --config_dir "$OUTPUT_DIR/profile_config" \
        --num_workers "$NUM_WORKERS" 2> "$OUTPUT_DIR/profile_config.log" | tail -1)"
    if [ -z "$PROFILE_CONFIG" ] || [ ! -f "$PROFILE_CONFIG" ]; then
        STATUS[profile]="config failed (see $OUTPUT_DIR/profile_config.log)"
        tail -20 "$OUTPUT_DIR/profile_config.log"
    else
        # The same configuration for the baseline, with the MACE model it reads.
        BASELINE_PROFILE_CONFIG="$OUTPUT_DIR/profile_config_baseline/training_config.yaml"
        "${UV[@]}" python - "$PROFILE_CONFIG" "$BASELINE_PROFILE_CONFIG" "$BASELINE_MODEL" <<'PYTHON'
import sys
from pathlib import Path

import yaml

source, target, model_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
target.parent.mkdir(parents=True, exist_ok=True)
training = yaml.safe_load(source.read_text())
architecture = yaml.safe_load(Path(training["model_config_path"]).read_text())
architecture["mace_config"]["model_path"] = model_path
architecture_path = target.parent / "architecture_config.yaml"
architecture_path.write_text(yaml.safe_dump(architecture, sort_keys=False))
training["model_config_path"] = str(architecture_path)
target.write_text(yaml.safe_dump(training, sort_keys=False))
PYTHON
        FAILED_PROFILES=""
        for REVISION in current baseline; do
            PROFILE_DIR="$OUTPUT_DIR/profile_$REVISION"
            mkdir -p "$PROFILE_DIR"
            RUN=("${UV[@]}")
            CONFIG="$PROFILE_CONFIG"
            if [ "$REVISION" = baseline ]; then
                RUN=(in_baseline "${UV[@]}")
                CONFIG="$BASELINE_PROFILE_CONFIG"
            fi
            log "  $REVISION"
            # This revision's profiling script in both: it only needs the
            # preprocessor's mace_featurizer, which the baseline has too.
            "${RUN[@]}" python scripts/profile_pretraining_step.py --training_config "$CONFIG" \
                --output_dir "$PROFILE_DIR" --compile --num_workers "$NUM_WORKERS" \
                > "$PROFILE_DIR/profile.log" 2>&1 \
                || { FAILED_PROFILES="$FAILED_PROFILES $REVISION"; tail -20 "$PROFILE_DIR/profile.log"; }
        done
        STATUS[profile]="${FAILED_PROFILES:+failed:$FAILED_PROFILES}"
        STATUS[profile]="${STATUS[profile]:-ok}"
    fi
fi

# ---------------------------------------------------------------- 4. smoke run
RUN_DIRECTORY=""
if skipped smoke; then
    STATUS[smoke]="skipped"
else
    log "4/4 pretraining smoke run (compile off, 400 + 20 batches)"
    SMOKE_LOG="$OUTPUT_DIR/smoke.log"
    CONFIG="$("${UV[@]}" python "${CHECKS[@]}" smoke-config \
        --model_path "$FEATURIZER" --pcqm4mv2 "$PCQM4MV2" --geom_drugs "$GEOM_DRUGS" \
        --output_base "$OUTPUT_DIR/runs" --config_dir "$OUTPUT_DIR/smoke_config" \
        --num_workers "$NUM_WORKERS" --epochs "${SMOKE_EPOCHS:-1}" 2> "$OUTPUT_DIR/smoke_config.log" | tail -1)"
    SNAPSHOT=""
    if [ -n "$CONFIG" ] && [ -f "$CONFIG" ]; then
        SNAPSHOT="$("${UV[@]}" python scripts/submit_job.py "$CONFIG" --no-submit 2>> "$OUTPUT_DIR/smoke_config.log" | tail -1)"
    fi
    if [ -z "$SNAPSHOT" ] || [ ! -f "$SNAPSHOT" ]; then
        STATUS[smoke]="config failed (see $OUTPUT_DIR/smoke_config.log)"
        tail -20 "$OUTPUT_DIR/smoke_config.log"
    else
        RUN_DIRECTORY="$(dirname "$SNAPSHOT")"
        STAGE_ARGUMENTS=()
        if [ -n "$STAGE_DIRECTORY" ]; then
            STAGE_ARGUMENTS=(--stage_directory "$STAGE_DIRECTORY")
        fi
        # Recompiles (if anything compiles) are logged, to be counted below.
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_LOGS="recompiles" \
            "${UV[@]}" python scripts/run_online_embedding_denoising_pretraining.py \
            --training_config "$SNAPSHOT" "${STAGE_ARGUMENTS[@]}" \
            --max_train_batches 400 --max_val_batches 20 > "$SMOKE_LOG" 2>&1
        SMOKE_EXIT=$?
        RECOMPILES="$(grep -ci 'recompil' "$SMOKE_LOG")"
        STATUS[smoke]="exit $SMOKE_EXIT, $RECOMPILES recompile log lines, run $RUN_DIRECTORY"
        [ "$SMOKE_EXIT" -eq 0 ] || tail -30 "$SMOKE_LOG"
    fi
fi

# ---------------------------------------------------------------- summary
echo
echo "================================ summary ================================"
if ! skipped benchmark; then
    for LAYOUT in "${LAYOUTS[@]}"; do
        echo "compute layout $LAYOUT:" | tee -a "$OUTPUT_DIR/summary.txt"
        "${UV[@]}" python "${CHECKS[@]}" summary --benchmark_dir "$OUTPUT_DIR/benchmark_$LAYOUT" \
            --baseline_dir "$BASELINE_BENCHMARK_DIR" | tee -a "$OUTPUT_DIR/summary.txt"
    done
fi
if [ -n "$RUN_DIRECTORY" ]; then
    "${UV[@]}" python "${CHECKS[@]}" summary --run_directory "$RUN_DIRECTORY" | tee -a "$OUTPUT_DIR/summary.txt"
fi
if ! skipped profile; then
    for REVISION in current baseline; do
        if [ -f "$OUTPUT_DIR/profile_$REVISION/summary.txt" ]; then
            echo "profile ($REVISION):" | tee -a "$OUTPUT_DIR/summary.txt"
            sed -n '1,3p' "$OUTPUT_DIR/profile_$REVISION/summary.txt" | tee -a "$OUTPUT_DIR/summary.txt"
        fi
    done
fi
echo
for STEP in tests benchmark profile smoke; do
    printf '%-10s %s\n' "$STEP" "${STATUS[$STEP]}" | tee -a "$OUTPUT_DIR/summary.txt"
done
echo "everything is in $OUTPUT_DIR"
