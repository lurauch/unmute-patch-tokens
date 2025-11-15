#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --array=1-5
#SBATCH --output=/dev/null
#SBATCH --job-name=ablate_as20k_amae_base
#SBATCH --time=2-15:00:00

# Define variables for dynamic naming
backbone="amae_base"
dataset="as20k"

# Define the combinations (excluding prototypical_binarized_simple p20)
# Task 1: prototypical_binarized_simple p1
# Task 2: prototypical_binarized_simple p5
# Task 3: prototypical_simple p1
# Task 4: prototypical_simple p5
# Task 5: prototypical_simple p20

if [[ $SLURM_ARRAY_TASK_ID -eq 1 ]]; then
    head="prototypical_binarized_simple"
    n_proto=1
elif [[ $SLURM_ARRAY_TASK_ID -eq 2 ]]; then
    head="prototypical_binarized_simple"
    n_proto=5
elif [[ $SLURM_ARRAY_TASK_ID -eq 3 ]]; then
    head="prototypical_simple"
    n_proto=1
elif [[ $SLURM_ARRAY_TASK_ID -eq 4 ]]; then
    head="prototypical_simple"
    n_proto=5
elif [[ $SLURM_ARRAY_TASK_ID -eq 5 ]]; then
    head="prototypical_simple"
    n_proto=20
fi

# Set dynamic log path INCLUDING num_prototypes in the name
job_name="hpo_${head}_${backbone}_${dataset}_p${n_proto}"
log_path="/mnt/work/lrauch/protopaper/logs/hpo/as20k/ablate2/${job_name}.log"

mkdir -p "/mnt/work/lrauch/protopaper/logs/hpo/as20k/ablate2"

# Redirect output to the dynamic log file
exec > "$log_path" 2>&1

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
echo "HF_HOME is set to: $HF_HOME"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

optimization_config="slurm_twoway_sobol_prot"

echo "Running optimization for head: $head (array task $SLURM_ARRAY_TASK_ID)"
echo "Using backbone: $backbone"
echo "Using dataset: $dataset"
echo "Using num_prototypes: $n_proto"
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
    head.num_prototypes=$n_proto
    optimization.experiment_name="HPO_${dataset}_${backbone}_${head}_p${n_proto}_ablate"
    optimization.study_name="HPO_${dataset}_${backbone}_${head}_p${n_proto}_ablate"
    datamodule.num_workers=8
    datamodule.pin_memory=True
)
python optimize_hparams.py "${PY_ARGS[@]}"

echo "Completed optimization for head: $head with $n_proto prototypes"

