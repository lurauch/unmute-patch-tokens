#!/usr/bin/env zsh
#SBATCH --partition=service
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --gres=gpu:0
#SBATCH --job-name=precompute_launcher
#SBATCH --output=/mnt/work/$USER/protopaper/logs/precompute_launcher.log

source ~/.zshrc
conda activate probing
cd /mnt/home/$USER/projects/prototypical

# Sweep lists
BACKBONES="eat_base,sslam"
DATASETS="urban-sed"

LOG_ROOT="/mnt/work/$USER/protopaper/logs/precompute"

python precompute_features.py --multirun \
  hydra/launcher=cpu paths=cluster \
  backbone="${BACKBONES}" \
  dataset="${DATASETS}" \
  hydra.sweep.dir="${LOG_ROOT}/\${now:%Y-%m-%d_%H-%M}" \
  hydra.sweep.subdir='${dataset.name}_${backbone.name}'