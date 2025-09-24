#!/usr/bin/env zsh
#SBATCH --partition=main
#SBATCH --cpus-per-task=32
#SBATCH --mem=150GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=hpo_spass_sequential
#SBATCH --output=/mnt/work/anonymous/protopaper/logs/hpo/hpo_spass_sequential_%a.log
#SBATCH --array=1-8

echo "Setting Hugging Face cache environment..."
export HF_HOME="/mnt/work/anonymous/protopaper/data/hf_cache"
echo "HF_HOME is set to: $HF_HOME"

echo "Activating Conda environment..."
source ~/.zshrc
conda activate probing
cd /mnt/home/anonymous/projects/prototypical

# Define arrays
heads=("prototypical_binarized" "prototypical" "attentive" "convprobe" "efficient_probing" "linear" "linear_concat" "mlp")
backbones=("amae_base" "asit_base" "beats_base_iter3" "sslam_base")

# Get the head for this array task
head=${heads[$SLURM_ARRAY_TASK_ID]}

# Set optimization config based on head type
if [[ "$head" == "prototypical" || "$head" == "prototypical_binarized" ]]; then
    optimization_config="slurm_twoway_sobol_prot"
else
    optimization_config="slurm_twoway_sobol"
fi

echo "Running optimization for head: $head (array task $SLURM_ARRAY_TASK_ID)"
echo "Will run sequentially for all backbones: ${backbones[@]}"
echo "Using optimization config: $optimization_config"
echo "=========================================="

# Run each backbone sequentially
for backbone in "${backbones[@]}"; do
	echo "Starting backbone: $backbone"
	echo "----------------------------------------"

	# EDIT: update job name at runtime so squeue shows head+backbone
	scontrol update JobId=$SLURM_JOB_ID JobName="hpo_spass_${head}_${backbone}"

	# EDIT: per-backbone log file
	LOG_DIR="/mnt/work/anonymous/protopaper/logs/hpo"
	mkdir -p "$LOG_DIR"
	LOG_FILE="${LOG_DIR}/hpo_spass_${head}_${backbone}_job${SLURM_JOB_ID}_task${SLURM_ARRAY_TASK_ID}.log"

	python optimize_hparams.py \
		paths=cluster \
		head=$head \
		dataset=audio/spass \
		backbone=$backbone \
		optimization=$optimization_config \
		mlflow_uri=sqlite:////mnt/work/anonymous/protopaper/exps.db \
		trainer.accelerator=gpu \
		optimization.reset_study=false >> "$LOG_FILE" 2>&1

	echo "Completed backbone: $backbone"
	echo "----------------------------------------"
done

echo "Completed all backbones for head: $head"