#!/bin/bash
# Usage: sbatch feasibility/slurm/written_cost.sbatch 8b [--limit 10]
#SBATCH --job-name=written_cost
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate jspace
export HF_HOME=/home/msai/c250084/hf_cache
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$SLURM_SUBMIT_DIR/feasibility"
python written_cost.py --model "$@"
