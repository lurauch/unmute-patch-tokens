# Probing Benchmark in (Multi-Label) Audio Classification 

## Setup
```
conda create -n probing python=3.11.9 -y
pip install -r requirements.txt
```

## Overview

The workflow consists of three main steps:
1. **Embedding computation**: Extract and cache features from backbone models. While our caching method allows this to be done on-the-fly, we found it more practical to separate this step when running on Slurm.
2. **Hyperparameter optimization (HPO)**: Use Optuna to find best hyperparameters. 
3. **Final training**: Train models with optimized hyperparameters.

> Note: Before running the workflow, make sure to adjust the `data_path` in the `paths/cluster.yaml` or `paths/local.yaml` file to the path where you want to store the data etc. 

## Stage 1: Feature Precomputation
Pre-extract features from backbone models to speed up hyperparameter optimization by avoiding repeated feature extraction during HPO trials.

### Usage

#### Single Configuration
```bash
python precompute_features.py \
  paths=cluster \
  backbone=audio/eat_base \
  dataset=audio/urban_sed
```

#### Batch Processing with SLURM
Use the provided SLURM scripts for efficient batch processing:

```bash
# Submit array job for multiple backbones on AS-20K dataset
sbatch configs/slurm/features/as20k.sh

# Submit array job for FSD50K dataset
sbatch configs/slurm/features/fsd50k.sh
```

#### Configuration
Features are precomputed using the `precompute.yaml` config:
- **Input**: Raw audio/image data from datasets
- **Output**: Cached features saved as `.pth` files in `{data_path}/precache/{dataset_name}/{backbone_name}/`
- **Files created**: `train.pth`, `test.pth`, `valid.pth` (if validation split exists)


## Stage 2: Hyperparameter Optimization

### Purpose
Use Optuna with hybrid sampling (Sobol + TPE) to find optimal learning rates and weight decay values for different head architectures.

### Usage

#### Single HPO Run
```bash
python optimize_hparams.py \
  optimization=twoway_sobol_prot \
  optimization.reset_study=True \
  trainer.logger=null \
  paths=cluster \
  head=prototypical \
  dataset=audio/as20k \
  backbone=audio/amae_base
```

#### Batch HPO with SLURM
```bash
# Run HPO for all heads on AS-20K with AMAE backbone
sbatch configs/slurm/hpo/as20k/amae_base.sh
```

### Configuration Options

#### Optimization Configs
- `twoway_sobol`: Standard HPO for most heads
- `twoway_sobol_prot`: Extended search space for prototypical heads

#### Key Parameters
- `n_trials: 50`: Number of optimization trials
- `exploration_ratio: 0.50`: Fraction of trials using Sobol sampling
- `reeval_topk: 3`: Number of top configurations to re-evaluate
- `reeval_seeds: [0,1,2,3,4]`: Seeds for final evaluation

#### Search Space
```yaml
search_space:
  optimizer:
    lr: [2e-3, 8e-2]           # Learning rate range (log scale)
    weight_decay: [1e-5, 5e-4] # Weight decay range (log scale)
```

### Output
- **Study Results**: Optuna trials saved to journal files or database
- **Top-K Parameters**: JSON files with best hyperparameter configurations
- **Re-evaluation Results**: Performance statistics across multiple seeds



## Stage 3: Final Training

### Purpose
Train models using the optimized hyperparameters across multiple random seeds for robust performance evaluation.

### Usage

#### Extract Optimal Hyperparameters
From the re-evaluation JSON file, identify the best performing configuration:

```json
{
  "rank": 1,
  "params": {
    "optimizer.lr": 0.0,
    "optimizer.weight_decay": 0.0
  },
  "mean": 0.0,
  "std": 0.0
}
```

#### Run Final Training
```bash
python main.py \
  paths=cluster \
  head=prototypical \
  dataset=audio/as20k \
  backbone=audio/amae_base \
  optimizer.lr=0.00 \
  optimizer.weight_decay=0.0 \
  seed=0
```

#### Multiple Seeds
```bash
# Run across different seeds for statistical significance
for seed in 0 1 2 3 4; do
  python main.py \
    paths=cluster \
    head=prototypical \
    dataset=audio/as20k \
    backbone=audio/amae_base \
    optimizer.lr=0.038682684422733024 \
    optimizer.weight_decay=7.072037484709537e-05 \
    seed=$seed \
    experiment_name="final_eval_${seed}"
done
```

## Complete Workflow Example

Here's a complete example for the AS-20K dataset with AMAE backbone:

```bash
# 1. Precompute features
python precompute_features.py \
  paths=cluster \
  backbone=audio/amae_base \
  dataset=audio/as20k

# 2. Run hyperparameter optimization
python optimize_hparams.py \
  optimization=twoway_sobol_prot \
  optimization.reset_study=True \
  trainer.logger=null \
  paths=cluster \
  head=prototypical \
  dataset=audio/as20k \
  backbone=audio/amae_base

# 3. Extract best hyperparameters from JSON output
# (manually inspect reeval_top3_*.json file)

# 4. Run final training with optimal hyperparameters
python main.py \
  paths=cluster \
  head=prototypical \
  dataset=audio/as20k \
  backbone=audio/amae_base \
  optimizer.lr=0.00 \
  optimizer.weight_decay=0.0 \
  seed=42
```
