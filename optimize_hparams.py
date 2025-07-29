import optuna
from optuna.integration.mlflow import MLflowCallback
from optuna.samplers import QMCSampler, TPESampler
import hydra
import mlflow
import lightning as L
from lightning import seed_everything
from lightning.pytorch.callbacks import RichProgressBar
from optuna.pruners import MedianPruner
from util import HybridSampler

def objective(trial, base_cfg, experiment_name):
    """Define the objective function for Optuna optimization."""
    
    search_space = base_cfg.search_space
    
    # Common parameters for all head types
    lr = trial.suggest_float("optimizer.lr", *search_space.optimizer.lr, log=True)
    weight_decay = trial.suggest_float("optimizer.weight_decay", *search_space.optimizer.weight_decay, log=True)
    max_epochs = trial.suggest_categorical("trainer.max_epochs", search_space.trainer.max_epochs)
    
    # Head-specific parameters
    prototype_lr = None
    num_prototypes = None
    
    if base_cfg.head.name == "prototypical":
        if hasattr(search_space.optimizer, 'prototype_lr'):
            prototype_lr = trial.suggest_float("optimizer.prototype_lr", *search_space.optimizer.prototype_lr, log=True)
        if hasattr(search_space.head, 'num_prototypes'):
            num_prototypes = trial.suggest_categorical("head.num_prototypes", search_space.head.num_prototypes)
    
    # Create config for this trial
    cfg = base_cfg.copy()
    
    # Override with trial parameters (common)
    cfg.optimizer.lr = lr
    cfg.optimizer.weight_decay = weight_decay
    cfg.trainer.max_epochs = max_epochs
    
    # Override prototypical-specific parameters only if applicable
    if base_cfg.head.name == "prototypical":
        if prototype_lr is not None:
            cfg.optimizer.prototype_lr = prototype_lr
        if num_prototypes is not None:
            cfg.head.num_prototypes = num_prototypes
    
    try:
        trainer, val_metric = train_and_evaluate(cfg, trial, experiment_name)
        return val_metric
        
    except Exception as e:
        print(f"Trial {trial.number} failed: {e}")
        raise optuna.TrialPruned()

def train_and_evaluate(cfg, trial, experiment_name):  # Pass experiment_name, not experiment_id
    """Train model and return validation metric."""
    seed_everything(cfg.seed)
    
    from builder import build_dataset, build_model, flatten_cfg
    from data.datamodule import DataModule
    
    train_ds, test_ds, num_classes = build_dataset(cfg)
    feature_dim = cfg.backbone.feature_dim
    
    datamodule = DataModule(
        train_dataset=train_ds,
        val_dataset=test_ds,
        test_dataset=test_ds,
        train_batch_size=cfg.datamodule.train_batch_size,
        predict_batch_size=cfg.datamodule.predict_batch_size,
    )
    
    model = build_model(cfg, feature_dim, num_classes)
    
    # Determine the correct metric name based on dataset type
    if cfg.dataset.name in ["as-20k", "fsd50k", "desed", "urban-sed", "spass", "coco14", "voc2007", "coco17", "ade20k"]:
        metric_name = "val_map"  # multilabel
    else:
        metric_name = "val_acc"  # multiclass
    
    logger = None
    if cfg.trainer.logger == "mlflow":
        from lightning.pytorch.loggers import MLFlowLogger
        logger = MLFlowLogger(
            experiment_name=experiment_name,  # Use the existing experiment name
            tracking_uri=cfg.mlflow_uri,
            run_name=f"trial_{trial.number}",
            save_dir=None  # Don't create lightning_logs folder
        )
        
        hparams = flatten_cfg(cfg)
        hparams.update({
            "trial_number": trial.number,
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_params": sum(p.numel() for p in model.parameters())
        })
        model.save_hyperparameters(hparams)
    
    from lightning.pytorch.callbacks import EarlyStopping
    from optuna.integration import PyTorchLightningPruningCallback
    
    callbacks = [
        RichProgressBar(),
        PyTorchLightningPruningCallback(trial, monitor=metric_name),
        EarlyStopping(monitor=metric_name, mode="max", patience=10),

    ]
    
    trainer = L.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        logger=logger,
        enable_checkpointing=cfg.trainer.enable_checkpointing,
        callbacks=callbacks,
        enable_progress_bar=True,
        check_val_every_n_epoch=1,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
    )
    
    trainer.fit(
        model,
        train_dataloaders=datamodule.train_dataloader(),
        val_dataloaders=datamodule.val_dataloader()
    )
    
    val_metric = trainer.callback_metrics.get(metric_name)
    if val_metric is None:
        print(f"Warning: {metric_name} not found in callback_metrics. Available metrics: {list(trainer.callback_metrics.keys())}")
        val_metric = 0.0
    
    return trainer, float(val_metric)

def get_or_create_experiment(experiment_name, tracking_uri):
    """Simple and reliable experiment creation."""
    mlflow.set_tracking_uri(tracking_uri)
    
    try:
        # Try to create new experiment
        experiment_id = mlflow.create_experiment(experiment_name)
        experiment = mlflow.get_experiment(experiment_id)
        print(f"Created new experiment: {experiment_name}")
        return experiment
        
    except:
        # If creation fails, get existing experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is not None:
            print(f"Using existing experiment: {experiment_name}")
            return experiment
        else:
            # Last resort: create with timestamp
            import time
            fallback_name = f"{experiment_name}_{int(time.time())}"
            experiment_id = mlflow.create_experiment(fallback_name)
            return mlflow.get_experiment(experiment_id)

@hydra.main(version_base=None, config_path="configs", config_name="optimize")
def optimize(cfg):
    """Main optimization function."""
        
    # Get or create experiment safely
    experiment = get_or_create_experiment(cfg.experiment_name, cfg.mlflow_uri)
    experiment_name = experiment.name  # Get the actual experiment name
    
    print(f"Using experiment: {experiment_name} (ID: {experiment.experiment_id})")
    
    # Setup Optuna study with Sobol sampler
    #sampler = QMCSampler(qmc_type="sobol")
    # sampler = TPESampler(
    #     seed=cfg.seed,
    #     n_startup_trials=5,  # Use random for first 10 trials
    #     n_ei_candidates=24,   # Number of candidates to evaluate
    # )

    sampler = HybridSampler(
        exploration_trials=10,
        seed=cfg.seed
    )

    pruner = MedianPruner(
        n_startup_trials=10,    # Don't prune first 10 trials
        n_warmup_steps=5,       # Don't prune before epoch 5
        interval_steps=2,       # Check every 2 epochs (not every epoch)
        n_min_trials=3          # Need at least 3 trials before pruning
    )
    
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=cfg.study_name,
        storage=f"sqlite:///{cfg.storage_path}",
        load_if_exists=True,
        pruner=pruner,
    )
    
    # Create MLflow callback WITHOUT experiment creation
    # mlflc = MLflowCallback(
    #     tracking_uri=cfg.mlflow_uri,
    #     metric_name="val_map",
    #     create_experiment=False,  # Don't let callback create experiments
    #     mlflow_kwargs={"experiment_id": experiment_id}
    # )
    
    # Pass the config to objective
    study.optimize(
        lambda trial: objective(trial, cfg, experiment_name),  # Pass experiment_name
        n_trials=cfg.n_trials,
        timeout=cfg.timeout,
        show_progress_bar=True
    )
    
    # Handle case where no trials completed successfully
    try:
        print("Study statistics:")
        print(f"  Number of finished trials: {len(study.trials)}")
        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if len(completed_trials) > 0:
            print(f"  Best trial value: {study.best_value}")
            print("  Best trial params:")
            for key, value in study.best_params.items():
                print(f"    {key}: {value}")
        else:
            print("  No trials completed successfully!")
    except ValueError as e:
        print(f"Could not access best trial: {e}")
        print("This usually means no trials have completed successfully yet.")
    
    study.trials_dataframe().to_csv(f"optuna_results_{cfg.dataset.name}.csv")
    return study

if __name__ == "__main__":
    optimize()