#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=16
#SBATCH --mem=200GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=hpo
#SBATCH --output=/mnt/work/lrauch/protopaper/logs/hpo/grid_%A_%a.log
#SBATCH --array=0-39%8   # 4 * 5 * 2

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
export TRANSFORMERS_CACHE="/mnt/work/lrauch/protopaper/models"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

# Grid (order: dataset -> backbone -> head; head varies fastest)
datasets=(desed spass fsd50k as20k)                                   # nd=4
backbones=(amae_base asit_base beats_base_iter3 eat_base sslam_base)   # nb=5
heads=(prototypical_binarized prototypical)                            # nh=2

nd=${#datasets[@]}
nb=${#backbones[@]}
nh=${#heads[@]}

idx=${SLURM_ARRAY_TASK_ID}

# mapping: head fastest, then backbone, then dataset
h_idx=$(( idx % nh ))
b_idx=$(( (idx / nh) % nb ))
d_idx=$(( idx / (nh * nb) ))

# bounds guard
if (( d_idx >= nd || b_idx >= nb || h_idx >= nh )); then
  echo "Index out of range (idx=$idx d=$d_idx b=$b_idx h=$h_idx) -> exiting."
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