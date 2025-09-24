#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=150GB
#SBATCH --gres=gpu:1
#SBATCH --array=1-1
#SBATCH --output=/dev/null
#SBATCH --job-name=hpo_beats_base_iter3_fsd50k

# Define variables for dynamic naming
backbone="beats_base_iter3"
dataset="fsd50k"

# Define the heads array
#heads=("prototypical_binarized_simple" "prototypical" "attentive" "convprobe" "efficient_probing" "linear" "linear_concat" "mlp")
#heads=("prototypical_binarized_simple" "prototypical" "attentive" "linear_concat")
heads=("linear_concat")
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

if [[ $head == *prototypical* ]]; then
	PY_ARGS+=(head.num_prototypes=15)
fi

python optimize_hparams.py "${PY_ARGS[@]}"

echo "Completed optimization for head: $head"