#!/bin/bash
#SBATCH --job-name=stccc_iface_v2
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --array=0-51
#SBATCH --output=logs/iface_v2_%A_%a.out
# Interface scan v2 (iface_v2.py) with the random non-LR decoy pairs, one section per task:
# tasks 0-11 DLPFC, 12-35 MERFISH, 36-51 HER2. Writes results/{,abca1/,her2/}interface_v2/run2/.
set -euo pipefail
unset STCCC_ABCA1      # fixed 24-section MERFISH configuration
D=(); S=()
for s in 151507 151508 151509 151510 151669 151670 151671 151672 151673 151674 151675 151676; do D+=(dlpfc); S+=($s); done
for s in 24 25 28 29 34 35 40 41 46 47 52 53 58 59 64 65 68 69 76 77 84 85 88 89; do D+=(abca1); S+=($s); done
for s in 11 21 31 41 51 52 53 61 62 63 71 72 73 81 82 83; do D+=(her2); S+=($s); done
export STCCC_DATASET=${D[$SLURM_ARRAY_TASK_ID]}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd ${STCCC_REPO:?set STCCC_REPO to the repository root}/experiments
${CONDA_ENVS:-$HOME/miniconda3/envs}/spaVAE_env/bin/python -u iface_v2.py --run run2 --decoy --samples sample_${S[$SLURM_ARRAY_TASK_ID]}
