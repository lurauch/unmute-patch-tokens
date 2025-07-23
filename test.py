#%%
from datasets import load_dataset


dataset = load_dataset("Chand0320/fsd50k_hf", cache_dir="/mnt/lrauch/datasets/FSD50k")

#%%

dataset["train"][0]

#%%
import torch 
features, labels = torch.load("/home/datasets/326ea5fbcf613b4d100d7570357c5251_eat_large_FSD50K.pth")



#%%

features.keys()

#%%

features["patch_features"][0].shape

#%%

import optuna

#%%

optuna.integration.mlflow.MLflowCallback()

#%%

import mlflow

mlflow.set_tracking_uri("sqlite:///test.db")

for exp in mlflow.search_experiments():
    if exp.name.startswith("trial_") and exp.name.endswith("_desed_eat_base"):
        mlflow.delete_experiment(exp.experiment_id)

#%%

import mlflow

mlflow.set_tracking_uri("sqlite:///test.db")

# Delete the problematic experiment
for exp in mlflow.search_experiments(view_type=mlflow.entities.ViewType.ALL):
    if exp.name == "hyperopt_desed_eat_base":
        print(exp)
        mlflow.delete_experiment(exp.experiment_id)
        print(f"Deleted experiment: {exp.name}")


#%%

# inspect_mlflow.py
import mlflow
import sqlite3

def inspect_mlflow_db(db_path="test.db"):
    """Inspect what's in your MLflow database."""
    
    # MLflow view
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    experiments = mlflow.search_experiments()
    
    print("=== MLflow Experiments ===")
    for exp in experiments:
        print(f"  {exp.name} (ID: {exp.experiment_id}, Stage: {exp.lifecycle_stage})")
    
    # Direct SQLite view
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("SELECT experiment_id, name, lifecycle_stage FROM experiments")
    all_experiments = cursor.fetchall()
    
    print("\n=== All Database Entries ===")
    for exp_id, name, stage in all_experiments:
        print(f"  {name} (ID: {exp_id}, Stage: {stage})")
    
    conn.close()
#%%

inspect_mlflow_db()

#%%
#clean up 

import mlflow
import sqlite3

def clean_deleted_experiments(db_path="test.db"):
    """Actually remove deleted experiments from the database."""
    
    # Connect to the SQLite database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Find deleted experiments
    cursor.execute("""
        SELECT experiment_id, name, lifecycle_stage 
        FROM experiments 
        WHERE lifecycle_stage = 'deleted'
    """)
    
    deleted_experiments = cursor.fetchall()
    print(f"Found {len(deleted_experiments)} deleted experiments:")
    
    for exp_id, name, stage in deleted_experiments:
        print(f"  - {name} (ID: {exp_id}, Stage: {stage})")
    
    if deleted_experiments:
        # Remove deleted experiments and their runs
        for exp_id, name, stage in deleted_experiments:
            print(f"Removing deleted experiment: {name}")
            
            # Delete runs first (foreign key constraint)
            cursor.execute("DELETE FROM runs WHERE experiment_id = ?", (exp_id,))
            
            # Delete experiment
            cursor.execute("DELETE FROM experiments WHERE experiment_id = ?", (exp_id,))
        
        conn.commit()
        print(f"Removed {len(deleted_experiments)} deleted experiments")
    else:
        print("No deleted experiments found")
    
    conn.close()

#%%
clean_deleted_experiments()