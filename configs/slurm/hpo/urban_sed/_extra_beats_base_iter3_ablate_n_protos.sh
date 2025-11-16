#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --array=1-9
#SBATCH --output=/dev/null
#SBATCH --job-name=ablate_urban_sed_beats_base_iter3
#SBATCH --time=2-15:00:00

# Define variables for dynamic naming
backbone="beats_base_iter3"
dataset="urban_sed"

# Define the heads and prototype numbers
heads=("prototypical_binarized_simple" "prototypical_simple" "prototypical")
num_protos=(1 5 10)

# Calculate which head and num_proto for this array task
# 6 total combinations: task 1-3 = first head with 1,5,10 protos; task 4-6 = second head with 1,5,10 protos
head_idx=$(( ($SLURM_ARRAY_TASK_ID - 1) / 3 + 1 ))
proto_idx=$(( ($SLURM_ARRAY_TASK_ID - 1) % 3 + 1 ))

head=${heads[$head_idx]}
n_proto=${num_protos[$proto_idx]}

# Set dynamic log path INCLUDING num_prototypes in the name
job_name="hpo_${head}_${backbone}_${dataset}_p${n_proto}"
log_path="/mnt/work/lrauch/protopaper/logs/hpo/urban_sed/ablate2/${job_name}.log"

mkdir -p "/mnt/work/lrauch/protopaper/logs/hpo/urban_sed/ablate2"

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



