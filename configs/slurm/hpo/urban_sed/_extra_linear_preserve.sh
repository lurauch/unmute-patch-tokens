#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=100GB
#SBATCH --gres=gpu:1
#SBATCH --array=1-3
#SBATCH --output=/dev/null
#SBATCH --job-name=hpo_linear_preserve_urban_sed_plus
#SBATCH --time=2-15:00:00  

# Define variables for dynamic naming
head="linear_preserve"
dataset="urban_sed"

# Define the backbones array (extracted from all the .sh files in the directory)
#backbones=("amae_base" "asit_base" "beats_base_iter3" "beats_base_plus" "eat_base_plus" "sslam_base" "sslam_base_plus")
backbones=("eat_base_plus" "beats_base_iter3_plus" "sslam_base_plus")

# Get the backbone for this array task
backbone=${backbones[$SLURM_ARRAY_TASK_ID]}

# Set dynamic log path
job_name="hpo_${head}_${backbone}_${dataset}"
log_path="/mnt/work/lrauch/protopaper/logs/hpo/ablate_linearpreserve/${dataset}/${job_name}.log"

mkdir -p "/mnt/work/lrauch/protopaper/logs/hpo/ablate_linearpreserve/${dataset}"

# Redirect output to the dynamic log file
exec > "$log_path" 2>&1

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
echo "HF_HOME is set to: $HF_HOME"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing-v2
cd /mnt/home/lrauch/projects/prototypical

optimization_config="slurm_twoway_sobol"

echo "Running optimization for head: $head"
echo "Using backbone: $backbone (array task $SLURM_ARRAY_TASK_ID)"
echo "Using dataset: $dataset"
echo "Using optimization config: $optimization_config"
echo "Job name: $job_name"
echo "Log path: $log_path"
echo "=========================================="

PY_ARGS=(
    paths=cluster
    head=$head
    dataset=audio/$dataset
    backbone=audio/$backbone
    optimization=$optimization_config
    mlflow_uri=sqlite:////mnt/work/lrauch/protopaper/exps.db
    trainer.accelerator=gpu
    trainer.logger=null
    optimization.reset_study=true
    datamodule.num_workers=8
    datamodule.pin_memory=True  
    +trainer.num_nodes=1
    trainer.devices=1
)

python optimize_hparams.py "${PY_ARGS[@]}"

echo "Completed optimization for backbone: $backbone"


