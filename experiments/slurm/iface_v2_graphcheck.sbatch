#!/bin/bash
#SBATCH --job-name=stccc_gcheck
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:30:00
#SBATCH --array=0-1
#SBATCH --output=logs/gcheck_%A_%a.out
# MERFISH scan-graph sensitivity (iface_v2_graphcheck.py; diagnostic), 12 sections per task.
# Writes results/abca1/interface_v2/run4_graphcheck/.
set -euo pipefail
unset STCCC_ABCA1
S=(24 25 28 29 34 35 40 41 46 47 52 53 58 59 64 65 68 69 76 77 84 85 88 89)
L=(); for s in "${S[@]:$((SLURM_ARRAY_TASK_ID*12)):12}"; do L+=(sample_$s); done
export STCCC_DATASET=abca1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd ${STCCC_REPO:?set STCCC_REPO to the repository root}/experiments
${CONDA_ENVS:-$HOME/miniconda3/envs}/spaVAE_env/bin/python -u iface_v2_graphcheck.py --samples "${L[@]}"
