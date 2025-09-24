#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=50G
#SBATCH --gres=gpu:0
#SBATCH --array=1-4
#SBATCH --output=/dev/null
#SBATCH --job-name=precompute_esc50_rest

# Define variables for dynamic naming
dataset="esc50"

# Define the backbones array
#backbones=("amae_base" "asit_base" "beats_base_iter3" "beats_base_iter3+" "eat_base" "sslam_base")
#backbones=("beats_base_iter3" "beats_base_iter3_plus" "asit_base")
#backbones=("amae_base_plus" "eat_base_plus" "sslam_base_plus")
#backbones=("amae_base_plus" "amae_base" "asit_base" "beats_base_iter3" "beats_base_iter3_plus" "eat_base" "eat_base_plus" "sslam_base" "sslam_base_plus")
#backbones=("eat_base_plus" "amae_base" "amae_base_plus" "beats_base_iter3" "beats_base_iter3_plus")
backbones=("asit_base" "dasheng_base" "sslam_base" "sslam_base_plus")
#backbones=("amae_base_plus")
# Get the backbone for this array task
backbone=${backbones[$SLURM_ARRAY_TASK_ID]}

# Set dynamic job name and output log
job_name="precompute_${dataset}_${backbone}"
log_path="/mnt/work/anonymous/protopaper/logs/precompute/${job_name}.log"


# Redirect output to the dynamic log file
exec > "$log_path" 2>&1

echo "Setting Hugging Face cache environment..."

# This path is the same as in your paths/cluster.yaml
export HF_HOME="/mnt/work/anonymous/protopaper/data/hf_cache"

# Explicitly set the models cache path, which you had as a separate variable
export TRANSFORMERS_CACHE="/mnt/work/anonymous/protopaper/models"

mkdir -p "$HF_HOME"
mkdir -p "$TRANSFORMERS_CACHE"

echo "HF_HOME is set to: $HF_HOME"
echo "TRANSFORMERS_CACHE is set to: $TRANSFORMERS_CACHE"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/anonymous/projects/prototypical

echo "Running feature precomputation for:"
echo "Dataset: $dataset"
echo "Backbone: $backbone (array task $SLURM_ARRAY_TASK_ID)"
echo "Job name: $job_name"
echo "Log path: $log_path"
echo "=========================================="

# Run precompute_features.py without Hydra multirun
python precompute_features.py \
  paths=cluster \
  backbone=audio/$backbone \
  dataset=audio/$dataset

echo "Completed feature precomputation for dataset: $dataset, backbone: $backbone"