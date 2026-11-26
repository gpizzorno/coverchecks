#!/bin/bash
set -euo pipefail
mkdir -p logs runs/c3 runs/c6 runs/c10_undir runs/c11_undir runs/c14 runs/c15 runs/c15cal
[ -f data/email-enron-snap/email-Enron.txt.gz ] || { mkdir -p data/email-enron-snap && curl -L -o data/email-enron-snap/email-Enron.txt.gz https://snap.stanford.edu/data/email-Enron.txt.gz; }

sbatch -t 2-00:00 --mem-per-cpu=1G scripts/slurm/script.sbatch scripts/eval_mall_enron.py --keep-covers --out runs/c11_undir/mall_enron_r10h50.json
sbatch -t 1-00:00 --mem-per-cpu=1G scripts/slurm/script.sbatch scripts/eval_mall_enron.py --oslom-runs 3 --keep-covers --out runs/c11_undir/mall_enron_r3h3.json
