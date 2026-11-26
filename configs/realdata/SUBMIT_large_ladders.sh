#!/bin/bash
set -euo pipefail
mkdir -p logs runs/c3 runs/c6 runs/c10_undir runs/c11_undir runs/c14 runs/c15 runs/c15cal

sbatch -t 1-00:00 --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index lfr10k_index.json --out runs/c14/qv_lfr10k_index.json
sbatch -t 1-00:00 --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index r01_lfr10k_index.json --out runs/c14/qv_r01_lfr10k_index.json
sbatch -t 1-00:00 --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index r02_lfr10k_index.json --out runs/c14/qv_r02_lfr10k_index.json
sbatch -t 1-00:00 --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index r03_lfr10k_index.json --out runs/c14/qv_r03_lfr10k_index.json
sbatch -t 1-00:00 --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index r04_lfr10k_index.json --out runs/c14/qv_r04_lfr10k_index.json
sbatch -t 5-00:00 -p intermediate --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index lfr50k_index.json --out runs/c14/qv_lfr50k_index.json
sbatch -t 5-00:00 -p intermediate --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index r01_lfr50k_index.json --out runs/c14/qv_r01_lfr50k_index.json
sbatch -t 5-00:00 -p intermediate --mem-per-cpu=64G scripts/slurm/script.sbatch scripts/validate_quality_measures.py --large --index r02_lfr50k_index.json --out runs/c14/qv_r02_lfr50k_index.json
