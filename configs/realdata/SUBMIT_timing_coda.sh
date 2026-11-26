#!/bin/bash
set -euo pipefail
mkdir -p logs runs/c3 runs/c6 runs/c10_undir runs/c11_undir runs/c14 runs/c15 runs/c15cal
mkdir -p runs/c24

sbatch -t 1-00:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --methods CoDA --resume --out runs/c24/timing_coda.json
sbatch -t 1-00:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 100000 --methods CoDA --seeds 42 43 44 --timeout 255600 --resume --out runs/c24/timing_coda_100k.json
sbatch -t 1-00:00 --mem-per-cpu=6G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 200000 --methods CoDA --seeds 42 43 44 --timeout 255600 --resume --out runs/c24/timing_coda_200k.json
sbatch -t 3-00:00 --mem-per-cpu=12G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 500000 --methods CoDA --seeds 42 43 44 --timeout 255600 --resume --out runs/c24/timing_coda_500k.json
sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k10_ --sizes 10000 50000 --methods CoDA --timeout 255600 --resume --out runs/c24/timing_coda_k10.json
sbatch -t 1-00:00 --mem-per-cpu=6G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k30_ --sizes 10000 50000 --methods CoDA --timeout 255600 --resume --out runs/c24/timing_coda_k30.json
sbatch -t 2-00:00 --mem-per-cpu=8G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k60_ --sizes 10000 50000 --methods CoDA --timeout 255600 --resume --out runs/c24/timing_coda_k60.json
