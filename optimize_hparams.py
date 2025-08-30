import os
import json
import copy
import numpy as np
from datetime import datetime

import optuna
from optuna.integration.mlflow import MLflowCallback
from optuna.samplers import QMCSampler, TPESampler
from optuna.trial import TrialState
from optuna.pruners import SuccessiveHalvingPruner
from optuna import exceptions as optuna_exc
from optuna.storages import JournalStorage, RDBStorage
from optuna.storages.journal import JournalFileBackend


import hydra
import mlflow
import lightning as L
from lightning import seed_everything
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.callbacks import EarlyStopping


from util import HybridSampler

import torch
torch.set_float32_matmul_precision("medium")

from builder import (
    build_backbone, build_audio_data, build_image_data,
    image_multiclass_datasets, image_multilabel_datasets,
    audio_multiclass_datasets, audio_multilabel_datasets
)

# HPO objective (Stage A)
# -----------------------------
def objective(trial, base_cfg, experiment_name):
    """Define the objective function for Optuna optimization."""
    search_space = base_cfg.optimization.search_space

    # params to optimize
    lr = trial.suggest_float("optimizer.lr", *search_space.optimizer.lr, log=True)
    weight_decay = trial.suggest_float("optimizer.weight_decay", *search_space.optimizer.weight_decay, log=True)

    # IMPORTANT: isolate trial config to avoid cross-trial mutation
    cfg = copy.deepcopy(base_cfg)

    # Apply trial params
    cfg.optimizer.lr = lr
    cfg.optimizer.weight_decay = weight_decay

    # prototype_lr is the same as lr
    if hasattr(cfg.optimizer, "prototype_lr"):
        cfg.optimizer.prototype_lr = cfg.optimizer.lr

    try:
        # Get sampler type and create descriptive run name
        sampler_type = trial.user_attrs.get("sampler", "unknown")
        run_name = f"{base_cfg.head.name}_{trial.number}_{sampler_type}"
        
        # Stage A uses pruning
        _, val_metric = train_and_evaluate(
            cfg, trial, experiment_name, enable_pruning=base_cfg.optimization.enable_pruning, run_name=run_name
        )
        return val_metric
    
    except optuna.TrialPruned:
        print(f"Trial {trial.number} pruned")
        raise

    except Exception as e:
        print(f"Trial {trial.number} failed: {e}")
        raise optuna.TrialPruned()


# -----------------------------
# Train/Eval (pruned or full)
# -----------------------------
def train_and_evaluate(cfg, trial, experiment_name, *, enable_pruning=True, run_name=None):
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
        num_workers=cfg.datamodule.num_workers,
        pin_memory=cfg.datamodule.pin_memory,
        persistent_workers=cfg.datamodule.persistent_workers,
    )

    model = build_model(cfg, feature_dim, num_classes)

    # Metric
    if cfg.dataset.name in image_multilabel_datasets or cfg.dataset.name in audio_multilabel_datasets:
        metric_name = "val_map"  # multilabel
    else:
        metric_name = "val_multiclassaccuracy"  # multiclass

    logger = False
    if cfg.trainer.logger == "mlflow":
        from lightning.pytorch.loggers import MLFlowLogger
        logger = MLFlowLogger(
            experiment_name=experiment_name,
            tracking_uri=cfg.mlflow_uri,
            run_name=run_name if run_name is not None else ("trial" if enable_pruning else "reeval"),
            save_dir=None
        )
        hparams = flatten_cfg(cfg)
        hparams.update({
            "trial_number": getattr(trial, "number", -1),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_params": sum(p.numel() for p in model.parameters())
        })
        model.save_hyperparameters(hparams)
    else:
        print("No logger")

    callbacks = [EarlyStopping(monitor=metric_name, mode="max", patience=10)]

    if enable_pruning:
        from optuna.integration import PyTorchLightningPruningCallback
        callbacks.insert(0, PyTorchLightningPruningCallback(trial, monitor=metric_name))

    trainer = L.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        logger=logger,
        enable_checkpointing=cfg.trainer.enable_checkpointing,
        callbacks=callbacks,
        enable_progress_bar=getattr(cfg.trainer, "enable_progress_bar", False),
        #progress_bar_refresh_rate=10,
        check_val_every_n_epoch=1,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
    )
    try:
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
    
    finally:
        del trainer, model, datamodule
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# -----------------------------
# MLflow experiment helper
# -----------------------------
def get_or_create_experiment(experiment_name, tracking_uri):
    """Simple and reliable experiment creation."""
    mlflow.set_tracking_uri(tracking_uri)
    try:
        experiment_id = mlflow.create_experiment(experiment_name)
        experiment = mlflow.get_experiment(experiment_id)
        print(f"Created new experiment: {experiment_name}")
        return experiment
    except Exception:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is not None:
            print(f"Using existing experiment: {experiment_name}")
            return experiment
        else:
            import time
            fallback_name = f"{experiment_name}_{int(time.time())}"
            experiment_id = mlflow.create_experiment(fallback_name)
            return mlflow.get_experiment(experiment_id)


# Stage-B utilities
# -----------------------------
def _save_topk_params(study, out_path, topk=5):
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    completed = sorted(completed, key=lambda t: t.value, reverse=True)
    top = completed[:topk]
    payload = [{
        "rank": i + 1,
        "value": float(t.value),
        "params": t.params,
        "trial_number": t.number,
    } for i, t in enumerate(top)]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return top


def _reeval_topk(top_trials, base_cfg, experiment_name, seeds=(0, 1, 2)):
    results = []
    for i, t in enumerate(top_trials, start=1):
        params = t.params
        scores = []
        for s in seeds:
            cfg = copy.deepcopy(base_cfg)
            cfg.optimizer.lr = params["optimizer.lr"]
            cfg.optimizer.weight_decay = params["optimizer.weight_decay"]
            # ✅ max_epochs is fixed; do NOT read from params
            if hasattr(cfg.optimizer, "prototype_lr"):
                cfg.optimizer.prototype_lr = cfg.optimizer.lr

            cfg.seed = int(s)

            # Full run, NO pruning
            _, score = train_and_evaluate(
                cfg, t, experiment_name,
                enable_pruning=False,
                run_name=f"reeval_t{t.number}_seed{s}"
            )
            scores.append(float(score))

        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        results.append({
            "rank": i,
            "base_trial": t.number,
            "params": params,
            "seeds": list(map(int, seeds)),
            "scores": scores,
            "mean": mean,
            "std": std,
            "mean_minus_half_std": float(mean - 0.5 * std),
        })
    return results


# Main optimize() with Stage A + B
# -----------------------------
@hydra.main(version_base=None, config_path="configs", config_name="probe_audio")
def optimize(cfg):
    """Main optimization function."""

    if cfg.trainer.logger == "mlflow":
        experiment = get_or_create_experiment(cfg.optimization.experiment_name, cfg.mlflow_uri)
        experiment_name = experiment.name
        print(f"Using MLflow experiment: {experiment_name} (ID: {experiment.experiment_id})")
    else:
        experiment_name = "offline"
        print("MLflow disabled: running in Optuna-only mode (no tracking server).")

    n_trials = getattr(cfg.optimization, "n_trials", None)
    exp_trials = getattr(cfg.optimization, "exploration_trials", None)
    exp_ratio = getattr(cfg.optimization, "exploration_ratio", None)
    if exp_trials is None:
        if exp_ratio is not None and n_trials is not None:
            raw = int(round(exp_ratio * n_trials))
            exp_trials = max(0, min(n_trials, raw))  # clamp to [0, n_trials]
        else:
            exp_trials = 10  # fallback

    print(f"HybridSampler exploration_trials={exp_trials} (n_trials={n_trials})")

    sampler = HybridSampler(
        exploration_trials=exp_trials,
        seed=cfg.seed
    )

    pruner = SuccessiveHalvingPruner(
        min_resource=15,
        reduction_factor=5,
        min_early_stopping_rate=0
    )

    backend = getattr(cfg.optimization, "storage_backend", "journal").lower()
    study_tag = f"{cfg.dataset.name}_{cfg.backbone.name}_{cfg.head.name}"
    
    if backend == "journal":
        journal_dir = getattr(cfg.optimization, "journal_dir",
                              os.path.join(cfg.paths.base, "optuna_journals"))
        os.makedirs(journal_dir, exist_ok=True)
        journal_path = os.path.join(journal_dir, f"{study_tag}.log")

        # reset_study: remove the journal (and lock) files BEFORE creating storage
        if getattr(cfg.optimization, "reset_study", False):
            for p in (journal_path, journal_path + ".lock"):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass
            print(f"[optuna] Reset: removed journal files for '{study_tag}'")

        # Use new JournalFileBackend (Optuna v4+)
        storage = JournalStorage(JournalFileBackend(journal_path))
        storage_desc = f"JournalStorage(file={journal_path})"

    elif backend == "sqlite":
        sqlite_path = cfg.optimization.storage_path  # e.g., /.../optuna_experiments.db
        sqlite_url = f"sqlite:///{sqlite_path}"
        storage = RDBStorage(url=sqlite_url)
        storage_desc = f"RDBStorage(url={sqlite_url})"

        if getattr(cfg.optimization, "reset_study", False):
            try:
                optuna.delete_study(study_name=cfg.optimization.study_name, storage=storage)  # noqa
            except Exception:
                pass
            # Optionally nuke file to be sure (dangerous if shared!):
            try:
                if os.path.exists(sqlite_path):
                    os.remove(sqlite_path)
                    print(f"[optuna] Reset: removed sqlite file {sqlite_path}")
            except OSError:
                pass

    elif backend == "postgres":
        rdb_uri = cfg.optimization.rdb_uri  # e.g., postgresql://USER:PASS@HOST:5432/optuna
        storage = RDBStorage(url=rdb_uri)
        storage_desc = f"RDBStorage(url={rdb_uri})"

        if getattr(cfg.optimization, "reset_study", False):
            try:
                optuna.delete_study(study_name=cfg.optimization.study_name, storage=storage)
                print(f"[optuna] Reset: deleted study '{cfg.optimization.study_name}' on Postgres")
            except optuna.exceptions.StudyNotFoundError:
                print(f"[optuna] Reset: no existing study '{cfg.optimization.study_name}' on Postgres")
    else:
        raise ValueError(f"Unknown optimization.storage_backend='{backend}'")

    print(f"[optuna] Using storage: {storage_desc}")


    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=cfg.optimization.study_name,
        storage=storage,
        load_if_exists=cfg.optimization.load_if_exists,
        pruner=pruner,
    )

    # ----- Stage A: HPO -----
    study.optimize(
        lambda trial: objective(trial, cfg, experiment_name),
        n_trials=cfg.optimization.n_trials,
        timeout=cfg.optimization.timeout,
        show_progress_bar=True,
        gc_after_trial=False
    )

    # Print stats
    try:
        print("Study statistics:")
        print(f"  Number of finished trials: {len(study.trials)}")
        completed_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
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

    # Persist Stage-A table
    try:
        out_csv = f"optuna_results_{cfg.dataset.name}.csv"
        study.trials_dataframe().to_csv(out_csv, index=False)
        print(f"Saved trials dataframe to {out_csv}")
    except Exception as e:
        print(f"Warning: failed to write trials dataframe: {e}")

    # ----- Stage B: top-k multi-seed re-eval -----
    topk = getattr(cfg.optimization, "reeval_topk", 3)
    seeds = tuple(getattr(cfg.optimization, "reeval_seeds", [0, 1, 2]))

    if topk > 0 and any(t.state == TrialState.COMPLETE for t in study.trials):
        combo_tag = cfg.optimization.study_name
        base_dir = cfg.optimization.results_dir
        results_dir = os.path.join(base_dir, cfg.dataset.name, cfg.backbone.name)
        os.makedirs(results_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H%M")  

        topk_path = os.path.join(results_dir, f"topk_params_{combo_tag}_{ts}.json")
        top_trials = _save_topk_params(study, topk_path, topk=topk)
        print(f"Saved top-{topk} params to {topk_path}")

        reeval = _reeval_topk(top_trials, cfg, experiment_name, seeds=seeds)
        reeval_path = os.path.join(results_dir, f"reeval_top{topk}_{combo_tag}_{ts}.json")
        with open(reeval_path, "w") as f:
            json.dump(reeval, f, indent=2)
        print(f"Saved re-eval summary to {reeval_path}")

        reeval_sorted = sorted(reeval, key=lambda r: r["mean_minus_half_std"], reverse=True)
        final_sel = reeval_sorted[0]
        print("Final selection (robust):")
        print(json.dumps(final_sel, indent=2))

    return study


if __name__ == "__main__":
    optimize()