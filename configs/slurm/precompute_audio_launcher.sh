#!/usr/bin/env zsh
#SBATCH --partition=service
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --gres=gpu:0
#SBATCH --job-name=precompute_launcher
#SBATCH --output=/mnt/work/lrauch/protopaper/logs/precompute_launcher_%j_%t.log

echo "test"
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

# Sweep lists
BACKBONES="amae_base,asit_base,beats_base_iter3,eat_base,sslam_base"
DATASETS="audio/desed"

LOG_ROOT="/mnt/work/lrauch/protopaper/logs/"

python precompute_features.py --multirun \
  hydra/launcher=cpu paths=cluster \
  backbone="${BACKBONES}" \
  dataset="${DATASETS}" \
  hydra.sweep.dir="${LOG_ROOT}/\${now:%Y-%m-%d_%H-%M}" \
  hydra.sweep.subdir='${dataset.name}_${backbone.name}'

echo "Jobs submitted, launcher completed"