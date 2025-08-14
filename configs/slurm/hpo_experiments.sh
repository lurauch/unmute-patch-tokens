#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=16
#SBATCH --mem=300GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=hpo
#SBATCH --output=/mnt/work/lrauch/protopaper/logs/hpo/grid_%A_%a.log
#SBATCH --array=1-160%8   # 8 concurrent jobs; adjust as needed

set -euo pipefail

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
export TRANSFORMERS_CACHE="/mnt/work/lrauch/protopaper/models"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

# Grid
datasets=(desed spass fsd50k as20k)
backbones=(amae_base asit_base beats_base_iter3 eat_base sslam_base)
heads=(prototypical_binarized prototypical attentive convprobe efficient_probing linear linear_concat mlp)

nd=${#datasets[@]}
nb=${#backbones[@]}
nh=${#heads[@]}

idx=${SLURM_ARRAY_TASK_ID}

d_idx=$(( idx % nd ))
b_idx=$(( (idx / nd) % nb ))
h_idx=$(( idx / (nd * nb) ))

# Bounds check (in case array range > grid)
if (( h_idx >= nh )); then
  echo "Index out of range for grid, exiting."
  exit 0
fi

# zsh arrays are 1-based
DATASET=${datasets[$((d_idx+1))]}
BACKBONE=${backbones[$((b_idx+1))]}
HEAD=${heads[$((h_idx+1))]}

echo "Task $SLURM_ARRAY_TASK_ID -> dataset=$DATASET, backbone=$BACKBONE, head=$HEAD"

python optimize_hparams.py \
  paths=cluster \
  dataset=audio/$DATASET \
  backbone="$BACKBONE" \
  head="$HEAD" \
  optimization=slurm_twoway_sobol \
  mlflow_uri=sqlite:////mnt/work/lrauch/protopaper/exps.db \
  trainer.accelerator=gpu

echo "Done: dataset=$DATASET, backbone=$BACKBONE, head=$HEAD"