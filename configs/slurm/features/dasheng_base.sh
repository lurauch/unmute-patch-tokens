#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --array=1-7
#SBATCH --output=/dev/null
#SBATCH --job-name=precompute_dasheng_base
#SBATCH --exclude=gpu-l40s-1

# Define variables for dynamic naming
backbone="dasheng_base"

# Define the datasets array
datasets=("hsn" "nbp" "nes" "per" "pow" "sne" "uhh")

# Get the dataset for this array task
dataset=${datasets[$SLURM_ARRAY_TASK_ID]}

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
echo "Dataset: $dataset (array task $SLURM_ARRAY_TASK_ID)"
echo "Backbone: $backbone"
echo "Job name: $job_name"
echo "Log path: $log_path"
echo "=========================================="

# Run precompute_features.py without Hydra multirun
python precompute_features.py \
  paths=cluster \
  backbone=audio/$backbone \
  dataset=audio/$dataset

echo "Completed feature precomputation for dataset: $dataset, backbone: $backbone"
