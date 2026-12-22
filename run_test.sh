#!/bin/bash
#SBATCH --job-name=geoformer-v2_non_augmented_small_test
#SBATCH --account=basic
#SBATCH --qos=base
#SBATCH --partition=amp16
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export WANDB_MODE=online

srun ./.venv/bin/python -u inference.py
srun ./.venv/bin/python -u inference.py meta.task=compute_metrics