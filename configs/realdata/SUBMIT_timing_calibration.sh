#!/bin/bash
set -euo pipefail
mkdir -p logs runs/c3 runs/c6 runs/c10_undir runs/c11_undir runs/c14 runs/c15 runs/c15cal

sbatch -t 1-00:00 -p shared --mem-per-cpu=3G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 200000 --methods OSLOM --seeds 42 --timeout 345600 --resume --out runs/c15cal/timing_oslom_200k_s42.json
sbatch -t 1-00:00 -p shared --mem-per-cpu=3G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 200000 --methods OSLOM --seeds 43 --timeout 345600 --resume --out runs/c15cal/timing_oslom_200k_s43.json
sbatch -t 1-00:00 -p shared --mem-per-cpu=3G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 200000 --methods OSLOM --seeds 44 --timeout 345600 --resume --out runs/c15cal/timing_oslom_200k_s44.json
sbatch -t 3-00:00 -p shared --mem-per-cpu=6G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 500000 --methods OSLOM --seeds 42 --timeout 345600 --resume --out runs/c15cal/timing_oslom_500k_s42.json
sbatch -t 3-00:00 -p shared --mem-per-cpu=6G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 500000 --methods OSLOM --seeds 43 --timeout 345600 --resume --out runs/c15cal/timing_oslom_500k_s43.json
sbatch -t 3-00:00 -p shared --mem-per-cpu=6G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 500000 --methods OSLOM --seeds 44 --timeout 345600 --resume --out runs/c15cal/timing_oslom_500k_s44.json
sbatch -t 1-00:00 -p shared --mem-per-cpu=2G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k60_ --sizes 10000 50000 --methods OSLOM --timeout 345600 --resume --out runs/c15cal/timing_oslom_k60.json
