#!/bin/bash
set -euo pipefail
mkdir -p logs runs/c3 runs/c6 runs/c10_undir runs/c11_undir runs/c14 runs/c15 runs/c15cal
mkdir -p runs/l58

sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --sizes 50000 --methods ego-splitting --settings '{"local":"leiden","min_community_size":10,"resolution":150}' --timeout 255600 --resume --out runs/l58/timing_ego_leiden_f10_r150.json
sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --sizes 50000 --methods ego-splitting --settings '{"local":"leiden","min_community_size":10,"resolution":125}' --timeout 255600 --resume --out runs/l58/timing_ego_leiden_f10_r125.json
sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --sizes 50000 --methods ego-splitting --settings '{"local":"leiden","min_community_size":10,"resolution":75}' --timeout 255600 --resume --out runs/l58/timing_ego_leiden_f10_r75.json
sbatch -t 0-08:00 --mem-per-cpu=4G scripts/slurm/script.sbatch scripts/eval_timing.py --sizes 50000 --methods ego-splitting --settings '{"local":"components","min_community_size":10,"resolution":25}' --timeout 255600 --resume --out runs/l58/timing_ego_components_f10_r25.json
sbatch -t 1-00:00 --mem-per-cpu=8G scripts/slurm/script.sbatch scripts/eval_timing.py --sizes 50000 --methods OSLOM --settings '{"threshold":0.2,"coverage":0.7}' --timeout 255600 --resume --out runs/l58/timing_oslom_t02_cp07.json
