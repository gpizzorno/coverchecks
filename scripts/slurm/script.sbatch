#!/bin/bash
#SBATCH --job-name=mltc-script
#SBATCH --partition=shared
#SBATCH --time=0-08:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/script_%j.out
#SBATCH --error=logs/script_%j.err
#SBATCH --open-mode=append
#SBATCH --no-requeue
# --no-requeue: when a node stops answering, a re-queue can start a second copy
# of the job while the first is still running, and both then write the same
# output from two nodes. A failed job is resubmitted instead.

# ---------------------------------------------------------------------------
# Run one script as a single job.
#
# 'sweep.sbatch' runs a planned grid as an array, this runs everything else.
#
# All #SBATCH lines must stay together at the top, before any other command:
# SLURM stops parsing them at the first non-comment line.
#
# Submit, passing the script and its arguments:
#   sbatch scripts/slurm/script.sbatch scripts/eval_diagnostics.py --preset enron --out runs/enron_diagnostics.json
#
# Override resources at submit time without editing this file:
#   sbatch -t 0-04:00 --mem-per-cpu=32G scripts/slurm/script.sbatch scripts/eval_diagnostics.py --preset enron \
#       --oslom-runs 3 --permute-weights 42 --out runs/enron_diagnostics_permuted.json
#
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT="${1:?usage: sbatch script.sbatch <script.py> [args...]}"
shift

mkdir -p logs runs

module load python/3.12.5-fasrc01

# Activate through conda.sh rather than `source activate`
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate coverchecks

# Call the interpreter by absolute path rather than trusting PATH. Activation
# can "succeed" while leaving PATH wrong: if $CONDA_PREFIX/bin holds no python
# (an interrupted env creation leaves exactly that), 'python' falls through to
# the base install and the job dies later at the first third-party import.
PYTHON="${CONDA_PREFIX:?conda activate failed: CONDA_PREFIX unset}/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "FATAL: no interpreter at $PYTHON (on $(hostname))." >&2
  exit 1
fi

if ! "$PYTHON" -c "import networkx, coverchecks" 2>/dev/null; then
  echo "FATAL: 'coverchecks' env incomplete on $(hostname)." >&2
  echo "  interpreter:  $PYTHON" >&2
  echo "  Run 'pip install -e .' from the repo root with the env active." >&2
  exit 1
fi

# The evaluation scripts shell out to the OSLOM binary, which is built per-architecture 
# and is not in the conda env.
if ! "$PYTHON" -c "
from coverchecks.methods.oslom import DEFAULT_BINARY
import sys
sys.exit(0 if DEFAULT_BINARY.exists() else 1)
"; then
  echo "WARNING: OSLOM binary not built on $(hostname); the OSLOM arms will be SKIPPED and" >&2
  echo "         this job will produce an SLPA-only answer. Build it with scripts/build_oslom.sh" >&2
  echo "         and resubmit if you wanted the full battery." >&2
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "python=$PYTHON"
echo "script=$SCRIPT args=$*"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} started=$(date -Is)"

"$PYTHON" -u "$SCRIPT" "$@"

echo "finished=$(date -Is)"
