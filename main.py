import sys
import os
import hydra
from omegaconf import OmegaConf
import lightning as L 
from lightning import seed_everything
from lightning.pytorch.callbacks import RichProgressBar, RichModelSummary, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from builder import build_dataset, build_model, flatten_cfg
from data.datamodule import DataModule
from datetime import datetime
import torch

torch.set_float32_matmul_precision("medium")
@hydra.main(version_base=None, config_path="configs", config_name="probe_audio.yaml")
def main(args):
    seed_everything(args.seed)
    print(OmegaConf.to_yaml(args))

    train_ds, test_ds, num_classes = build_dataset(args)
    feature_dim = args.backbone.feature_dim

    datamodule = DataModule( #TODO: rename
        train_dataset=train_ds,
        val_dataset=test_ds,
        test_dataset=test_ds,
        train_batch_size=args.datamodule.train_batch_size,
        predict_batch_size=args.datamodule.predict_batch_size,
    )

    hparams = flatten_cfg(args)
    model = build_model(args, feature_dim, num_classes)

    hparams["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hparams["total_params"] = sum(p.numel() for p in model.parameters())
    model.save_hyperparameters(hparams)

    callbacks = [
        RichProgressBar(),
        RichModelSummary(max_depth=1)
    ]

    save_ckpt = getattr(args, 'save_checkpoint', False)
    if save_ckpt:
        os.makedirs("saved_models/", exist_ok=True)
        checkpoint_callback = ModelCheckpoint(
            dirpath="saved_models/",
            filename=f"{args.dataset.name}_{args.head.name}_{args.backbone.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            save_on_train_epoch_end=True,
            every_n_epochs=args.trainer.max_epochs 
        )
        callbacks.append(checkpoint_callback)

    if sys.gettrace():
        print("Debugging, no logging")
        logger = None
    elif args.trainer.logger == "mlflow":
        logger = MLFlowLogger(
            experiment_name=args.experiment_name,
            tracking_uri=args.mlflow_uri,
            run_name=f"{args.dataset.name}_{args.head.name}_{args.backbone.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            save_dir=None
        )
    else:
        logger = None

    
    trainer = L.Trainer(
        max_epochs=args.trainer.max_epochs,
        accelerator=args.trainer.accelerator,
        devices=args.trainer.devices,
        precision=args.trainer.precision,
        logger=logger,
        enable_checkpointing=save_ckpt,
        callbacks=callbacks,
        num_sanity_val_steps=0
    )

    trainer.fit(
        model, 
        train_dataloaders=datamodule.train_dataloader(), 
        val_dataloaders=datamodule.val_dataloader()
    )
    #predictions = trainer.predict(model, datamodule.test_dataloader())

if __name__ == "__main__":
    main()





    # # Get indices for each class
    # labels = torch.tensor([label for _, label in train_ds])
    # unique_labels = torch.unique(labels)
    # samples_per_class = 50
    
    # # Get stratified subset indices
    # subset_indices = []
    # for label in unique_labels:
    #     class_indices = torch.where(labels == label)[0]
    #     perm = torch.randperm(len(class_indices))
    #     subset_indices.extend(class_indices[perm[:samples_per_class]].tolist())
    
    # train_ds = torch.utils.data.Subset(train_ds, subset_indices)
    # print(len(train_ds))

    #train_ds = torch.utils.data.Subset(train_ds, torch.randperm(len(train_ds))[:10_000])