#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=32
#SBATCH --mem=150GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=hpo_heads_beats
#SBATCH --output=/mnt/work/lrauch/protopaper/logs/hpo/hpo_heads_beats_urban_%a.log
#SBATCH --array=1-7

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
export TRANSFORMERS_CACHE="/mnt/work/lrauch/protopaper/models"
echo "HF_HOME is set to: $HF_HOME"
echo "TRANSFORMERS_CACHE is set to: $TRANSFORMERS_CACHE"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical

# Define the heads array
heads=("prototypical_binarized" "prototypical")
#"attentive" "convprobe" "efficient_probing" "linear" "linear_concat" "mlp")

# Get the head for this array task
head=${heads[$SLURM_ARRAY_TASK_ID]}

echo "Running optimization for head: $head (array task $SLURM_ARRAY_TASK_ID)"
echo "=========================================="

python optimize_hparams.py \
    paths=cluster \
    head=$head \
    dataset=audio/urban_sed \
    backbone=amae_base \
    optimization=slurm_twoway_sobol_prot \
    mlflow_uri=sqlite:////mnt/work/lrauch/protopaper/exps.db \
    trainer.accelerator=gpu \

echo "Completed optimization for head: $head"