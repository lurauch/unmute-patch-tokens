#!/usr/bin/env zsh
#SBATCH --partition=main
######SBATCH --time=00:60:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=300GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=test_hpo_proto
#SBATCH --output=/mnt/work/lrauch/protopaper/logs/test_hpo_proto.log

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/lrauch/protopaper/data/hf_cache"
export TRANSFORMERS_CACHE="/mnt/work/lrauch/protopaper/models"
echo "HF_HOME is set to: $HF_HOME"
echo "TRANSFORMERS_CACHE is set to: $TRANSFORMERS_CACHE"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/lrauch/projects/prototypical


python optimize_hparams.py \
  paths=cluster \
  head=prototypical_binarized \
  backbone=eat_base \
  optimization=slurm_twoway_sobol_prot \
  datamodule.train_batch_size=256 \
  datamodule.predict_batch_size=256 \
  mlflow_uri=sqlite:////mnt/work/lrauch/protopaper/exps.db     

