#!/usr/bin/env zsh
#SBATCH --partition=service
######SBATCH --time=00:60:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --gres=gpu:0
#SBATCH --job-name=precompute_launcher
#SBATCH --output=/mnt/work/lrauch/protopaper/logs/precompute_launcher.log

echo "Setting Hugging Face cache environment..."

# This path is the same as in your paths/cluster.yaml
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"

# Explicitly set the models cache path, which you had as a separate variable
export TRANSFORMERS_CACHE="/mnt/work/lrauch/protopaper/models"

mkdir -p "$HF_HOME"
mkdir -p "$TRANSFORMERS_CACHE"

echo "HF_HOME is set to: $HF_HOME"
echo "TRANSFORMERS_CACHE is set to: $TRANSFORMERS_CACHE"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

#BACKBONES="amae_base,asit_base,beats_base_iter3,eat_base,sslam_base"
DATASETS="audio/as20k"
BACKBONES="amae_base"
#BACKBONES="beats_base_iter3+"

LOG_ROOT="/mnt/work/lrauch/protopaper/logs/"

echo "Starting Hydra multirun..."
python precompute_features.py --multirun \
  hydra/launcher=cpu paths=cluster \
  backbone="${BACKBONES}" \
  dataset="${DATASETS}" \
  hydra.sweep.dir="${LOG_ROOT}/\${now:%Y-%m-%d_%H-%M}" \
  hydra.sweep.subdir='${dataset.name}_${backbone.name}'

echo "Jobs submitted, launcher completed"