#!/usr/bin/env zsh
set -euo pipefail

conda activate probing

cd "$(dirname "$0")/.."

# Lists to sweep (comma-separated)
#BACKBONES="eat_base,eat_large,sslam,amae,beats,asit"
BACKBONES="eat_base,sslam"
#DATASETS="as-20k,fsd50k,desed,urban-sed,spass,esc50"
DATASETS="urban-sed"

# Log root on cluster
LOG_ROOT="/mnt/work/$USER/protopaper/logs/precompute"

# Submit one Slurm job per combo via Hydra+Submitit (no wrapper Slurm script)
python precompute_features.py -m \
  hydra/launcher=launcher_slurm_precompute paths=cluster \
  backbone="${BACKBONES}" \
  dataset="${DATASETS}" \
  hydra.sweep.dir="${LOG_ROOT}/\${now:%Y-%m-%d_%H-%M}" \
  hydra.sweep.subdir='\${dataset.name}_\${backbone.name}' \
  "$@"