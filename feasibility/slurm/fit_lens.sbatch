#!/bin/bash
# Usage: sbatch feasibility/slurm/fit_lens.sbatch 3b
#SBATCH --job-name=fit_lens
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate jspace
export HF_HOME=/home/msai/c250084/hf_cache
export HF_HUB_OFFLINE=1   # models are downloaded on the login node first
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$SLURM_SUBMIT_DIR/feasibility"
python fit_lens.py --model "${1:-3b}" --n_prompts "${2:-400}"
