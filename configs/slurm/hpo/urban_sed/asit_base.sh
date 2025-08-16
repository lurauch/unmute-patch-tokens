#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=32
#SBATCH --mem=150GB
#SBATCH --gres=gpu:1
#SBATCH --array=1-1
#SBATCH --output=/dev/null
#SBATCH --job-name=hpo_asit_base_urban_sed

# Define variables for dynamic naming
backbone="asit_base"
dataset="urban_sed"

# Define the heads array
#heads=("prototypical_binarized" "prototypical_binarized_simple" "prototypical" "attentive" "convprobe" "efficient_probing" "linear" "linear_concat" "mlp")
heads=("prototypical_binarized_simple")
# Get the head for this array task
head=${heads[$SLURM_ARRAY_TASK_ID]}

# Set dynamic log path
job_name="hpo_${head}_${backbone}_${dataset}"
log_path="/mnt/work/lrauch/protopaper/logs/hpo/${job_name}.log"

mkdir -p "/mnt/work/lrauch/protopaper/logs/hpo"

# Redirect output to the dynamic log file
exec > "$log_path" 2>&1

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
echo "HF_HOME is set to: $HF_HOME"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

# Set optimization config based on head type
if [[ "$head" == "prototypical" || "$head" == "prototypical_binarized" || "$head" == "prototypical_binarized_simple" ]]; then
    optimization_config="slurm_twoway_sobol_prot"
else
    optimization_config="slurm_twoway_sobol"
fi

echo "Running optimization for head: $head (array task $SLURM_ARRAY_TASK_ID)"
echo "Using backbone: $backbone"
echo "Using dataset: $dataset"
echo "Using optimization config: $optimization_config"
echo "Job name: $job_name"
echo "Log path: $log_path"
echo "=========================================="

python optimize_hparams.py \
    paths=cluster \
    head=$head \
    dataset=audio/$dataset \
    backbone=audio/$backbone \
    optimization=$optimization_config \
    mlflow_uri=sqlite:////mnt/work/lrauch/protopaper/exps.db \
    trainer.accelerator=gpu \
    optimization.reset_study=false \
    trainer.logger=null \
    optimization.reset_study=true

echo "Completed optimization for head: $head"