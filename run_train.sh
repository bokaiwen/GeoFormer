#!/bin/bash
#SBATCH --job-name=geoformer-v2
#SBATCH --account=basic
#SBATCH --qos=base
#SBATCH --partition=amp16
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export WANDB_MODE=online

exec srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --kill-on-bad-exit=1 ./.venv/bin/python -u train.py "$@"
