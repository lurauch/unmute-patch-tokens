#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=32
#SBATCH --mem=150GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=hpo_heads_amae_spass
#SBATCH --output=/mnt/work/lrauch/protopaper/logs/hpo/hpo_heads_amae_spass_%a.log
#SBATCH --array=1-8

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
echo "HF_HOME is set to: $HF_HOME"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

# Define the heads array
heads=("prototypical_binarized" "prototypical" "attentive" "convprobe" "efficient_probing" "linear" "linear_concat" "mlp")

# Get the head for this array task
head=${heads[$SLURM_ARRAY_TASK_ID]}

# Set optimization config based on head type
if [[ "$head" == "prototypical" || "$head" == "prototypical_binarized" ]]; then
    optimization_config="slurm_twoway_sobol_prot"
else
    optimization_config="slurm_twoway_sobol"  # or whatever default you want
fi

echo "Running optimization for head: $head (array task $SLURM_ARRAY_TASK_ID)"
echo "Using optimization config: $optimization_config"
echo "=========================================="

python optimize_hparams.py \
    paths=cluster \
    head=$head \
    dataset=audio/spass \
    backbone=amae_base \
    optimization=$optimization_config \
    mlflow_uri=sqlite:////mnt/work/lrauch/protopaper/exps.db \
    trainer.accelerator=gpu \
    optimization.reset_study=false \
    trainer.logger=null

echo "Completed optimization for head: $head"