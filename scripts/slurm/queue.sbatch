#!/bin/bash
#SBATCH --job-name=mltc-queue
#SBATCH --partition=shared
#SBATCH --time=0-08:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --output=logs/queue_%A_%a.out
#SBATCH --error=logs/queue_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --no-requeue
# --no-requeue: when a node stops answering, a re-queue can start a second copy
# of an element while the first is still running. Both then append to the same
# part files from two nodes, which on network storage leaves NUL bytes and
# spliced lines that no resume repairs. A failed element is queued again with
# 'queue --pending' instead; 'quarantine' sets aside what a duplicate damaged.

# ---------------------------------------------------------------------------
# Many sweeps through one array: each element runs a block of units, one slice
# of one sweep per line of a queue file, one after another.
#
# All #SBATCH lines must stay together at the top, before any other command:
# SLURM stops parsing them at the first non-comment line.
#
# Write the queue files and get the exact lines to submit with:
#   python -m coverchecks.cluster queue --list configs/battery/<campaign>/PLAN.tsv \
#       --out queues/<name> --per-task 20
# which prints, per queue file:
#   sbatch --array=1-<N> scripts/slurm/queue.sbatch queues/<name>.01.units 20
#
# The per-task number is part of the queue: element i runs lines
# (i-1)*K+1 .. i*K, so submitting with a different K than the queue was
# written for runs the wrong blocks. Pass the number 'queue' printed.
#
# Throttle a large array so it does not take a whole partition:
#   sbatch --array=1-1000%200 scripts/slurm/queue.sbatch queues/campaign.01.units 20
#
# After a partial run, write the unfinished slices to a NEW stem, and only
# once the old array has finished: an element reads its block when it starts,
# so rewriting a file that pending elements will read hands them wrong blocks.
#   python -m coverchecks.cluster queue --list ... \
#       --out queues/<name>_r1 --per-task 20 --pending
#
# Set COVERCHECKS_NO_RESUME=1 to recompute combinations already recorded.
# ---------------------------------------------------------------------------

set -euo pipefail

UNITS="${1:?usage: sbatch --array=1-N queue.sbatch <queue.units> <per_task> [data_dir]}"
PER_TASK="${2:?usage: sbatch --array=1-N queue.sbatch <queue.units> <per_task> [data_dir]}"
DATA_DIR="${3:-data}"

mkdir -p logs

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
  echo "  Two causes look identical here—check in this order:" >&2
  echo "  1. INHERITED ENVIRONMENT. sbatch --export=ALL copies the submitting shell's" >&2
  echo "     CONDA_* vars into the job, so CONDA_PREFIX can point at an env this node" >&2
  echo "     never activated. Verify by running the same check interactively:" >&2
  echo "       salloc -p test -t 0-00:10 -c 1 --mem 4G" >&2
  echo "       source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate coverchecks" >&2
  echo "       ls \"\$CONDA_PREFIX/bin/python\"" >&2
  echo "     If that works, the env is FINE and the problem is inheritance—resubmit" >&2
  echo "     with --export=NONE, or keep using this absolute-path activation." >&2
  echo "  2. Only if the interactive check ALSO fails, the env is genuinely incomplete:" >&2
  echo "       mamba env remove -y -n coverchecks && mamba create -y -n coverchecks python=3.12" >&2
  exit 1
fi

if ! "$PYTHON" -c "import networkx, coverchecks" 2>/dev/null; then
  echo "FATAL: 'coverchecks' env incomplete on $(hostname)." >&2
  echo "  interpreter:  $PYTHON" >&2
  echo "  Run 'pip install -e .' from the repo root with the env active." >&2
  "$PYTHON" -c "import networkx" 2>&1 | sed 's/^/  /' >&2
  exit 1
fi

# Each task owns ONE core, but BLAS defaults to one thread per core on the whole
# node. Without this, dozens of single-core tasks each spawn dozens of threads,
# oversubscribe the node, and the array runs slower than working serially.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "python=$PYTHON"
echo "host=$(hostname) queue=$UNITS element=${SLURM_ARRAY_TASK_ID:-1} per_task=$PER_TASK started=$(date -Is)"

# The element comes from SLURM_ARRAY_TASK_ID. A unit that fails is reported and
# the rest of the block still runs; the element then exits non-zero, which
# sacct shows as FAILED, and 'queue --pending' finds the slice again.
"$PYTHON" -m coverchecks.cluster run-units \
  --units "$UNITS" \
  --per-task "$PER_TASK" \
  --data-dir "$DATA_DIR" \
  ${COVERCHECKS_NO_RESUME:+--no-resume}

echo "finished=$(date -Is)"
