#!/bin/bash
# Usage: sbatch feasibility/slurm/token_onset.sbatch
#SBATCH --job-name=token_onset
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=30G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate jspace
export HF_HOME=/home/msai/c250084/hf_cache
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$SLURM_SUBMIT_DIR/feasibility"
python token_onset.py --model 8b && python token_onset.py --model 3b
