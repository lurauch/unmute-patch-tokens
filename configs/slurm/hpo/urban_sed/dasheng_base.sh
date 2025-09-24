#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=100GB
#SBATCH --gres=gpu:1
#SBATCH --array=1-1
#SBATCH --output=/dev/null
#SBATCH --job-name=hpo_dasheng_base_urban_sed

# Define variables for dynamic naming
backbone="dasheng_base"
dataset="urban_sed"

# Define the heads array
#heads=("prototypical_binarized_simple" "prototypical" "attentive" "simpool" "abmilp" "convprobe" "efficient_probing" "linear" "linear_concat" "mlp" "mlp_concat")
heads=("mlp")
#heads=("prototypical_binarized_simple" "prototypical" "attentive" "convprobe" "efficient_probing" "linear" "linear_concat" "mlp")
# Get the head for this array task
head=${heads[$SLURM_ARRAY_TASK_ID]}

# Set dynamic log path
job_name="hpo_${head}_${backbone}_${dataset}"
log_path="/mnt/work/anonymous/protopaper/logs/hpo/${dataset}/${job_name}.log"

mkdir -p "/mnt/work/anonymous/protopaper/logs/hpo/${dataset}"

# Redirect output to the dynamic log file
exec > "$log_path" 2>&1

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/anonymous/protopaper/data/hf_cache"
echo "HF_HOME is set to: $HF_HOME"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/anonymous/projects/prototypical

if [[ $head == *prototypical* ]]; then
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

PY_ARGS=(
    paths=cluster
    head=$head
    dataset=audio/$dataset
    backbone=audio/$backbone
    optimization=$optimization_config
    mlflow_uri=sqlite:////mnt/work/anonymous/protopaper/exps.db
    trainer.accelerator=gpu
    trainer.logger=null
    optimization.reset_study=true
)

python optimize_hparams.py "${PY_ARGS[@]}"

echo "Completed optimization for head: $head"