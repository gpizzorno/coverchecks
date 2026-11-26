#!/bin/bash
set -euo pipefail
mkdir -p logs runs/c3 runs/c6 runs/c10_undir runs/c11_undir runs/c14 runs/c15 runs/c15cal
mkdir -p runs/c20

sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --methods CPMd --resume --out runs/c20/timing_cpmd.json
sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 100000 --methods CPMd --seeds 42 43 44 --timeout 255600 --resume --out runs/c20/timing_cpmd_100k.json
sbatch -t 0-08:00 --mem-per-cpu=6G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 200000 --methods CPMd --seeds 42 43 44 --timeout 255600 --resume --out runs/c20/timing_cpmd_200k.json
sbatch -t 0-08:00 --mem-per-cpu=12G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 500000 --methods CPMd --seeds 42 43 44 --timeout 255600 --resume --out runs/c20/timing_cpmd_500k.json
sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k10_ --sizes 10000 50000 --methods CPMd --timeout 255600 --resume --out runs/c20/timing_cpmd_k10.json
sbatch -t 0-08:00 --mem-per-cpu=16G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k30_ --sizes 10000 50000 --methods CPMd --timeout 255600 --resume --out runs/c20/timing_cpmd_k30.json
sbatch -t 3-00:00 --mem-per-cpu=32G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k60_ --sizes 10000 --methods CPMd --seeds 42 --timeout 255600 --resume --out runs/c20/timing_cpmd_k60_s42.json
sbatch -t 3-00:00 --mem-per-cpu=32G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k60_ --sizes 10000 --methods CPMd --seeds 43 --timeout 255600 --resume --out runs/c20/timing_cpmd_k60_s43.json
sbatch -t 3-00:00 --mem-per-cpu=32G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k60_ --sizes 10000 --methods CPMd --seeds 44 --timeout 255600 --resume --out runs/c20/timing_cpmd_k60_s44.json
sbatch -t 0-08:00 --mem-per-cpu=8G scripts/slurm/script.sbatch scripts/eval_timing.py --methods 'link communities' --resume --out runs/c20/timing_linkcomm.json
sbatch -t 0-08:00 --mem-per-cpu=8G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 100000 --methods 'link communities' --seeds 42 43 44 --timeout 255600 --resume --out runs/c20/timing_linkcomm_100k.json
sbatch -t 0-08:00 --mem-per-cpu=16G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 200000 --methods 'link communities' --seeds 42 43 44 --timeout 255600 --resume --out runs/c20/timing_linkcomm_200k.json
sbatch -t 0-08:00 --mem-per-cpu=36G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_ --sizes 500000 --methods 'link communities' --seeds 42 43 44 --timeout 255600 --resume --out runs/c20/timing_linkcomm_500k.json
sbatch -t 0-08:00 --mem-per-cpu=8G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k10_ --sizes 10000 50000 --methods 'link communities' --timeout 255600 --resume --out runs/c20/timing_linkcomm_k10.json
sbatch -t 0-08:00 --mem-per-cpu=16G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k30_ --sizes 10000 50000 --methods 'link communities' --timeout 255600 --resume --out runs/c20/timing_linkcomm_k30.json
sbatch -t 0-08:00 --mem-per-cpu=28G scripts/slurm/script.sbatch scripts/eval_timing.py --large --prefix scale_k60_ --sizes 10000 50000 --methods 'link communities' --timeout 255600 --resume --out runs/c20/timing_linkcomm_k60.json
