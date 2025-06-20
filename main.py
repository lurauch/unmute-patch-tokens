import hydra
import torch 
from omegaconf import OmegaConf
import lightning as L 
from lightning import seed_everything
from builder import build_dataset, build_model
from data.datamodule import ImageDataModule

@hydra.main(version_base=None, config_path="configs", config_name="probe.yaml")
def main(args):
    seed_everything(args.seed)
    print(OmegaConf.to_yaml(args))

    train_ds, test_ds, num_classes = build_dataset(args)
    print(len(train_ds))

    if isinstance(train_ds[0][0], dict):
        feature_dim = len(train_ds[0][0]['cls_features'])
    else: 
        feature_dim = len(train_ds[0][0])
    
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
    print(len(train_ds))

    #train_ds = torch.utils.data.Subset(train_ds, torch.randperm(len(train_ds))[:800])

    datamodule = ImageDataModule(
        train_dataset=train_ds,
        val_dataset=test_ds,
        test_dataset=test_ds,
        train_batch_size=args.datamodule.train_batch_size,
        predict_batch_size=args.datamodule.predict_batch_size,
    )

    model = build_model(args, feature_dim, num_classes)
    
    trainer = L.Trainer(
        max_epochs=args.trainer.max_epochs,
        accelerator=args.trainer.accelerator,
        devices=args.trainer.devices,
        precision=args.trainer.precision,
        logger=args.trainer.logger,
        enable_checkpointing=args.trainer.enable_checkpointing
    )

    trainer.fit(
        model, 
        train_dataloaders=datamodule.train_dataloader(), 
        val_dataloaders=datamodule.val_dataloader()
    )
    #predictions = trainer.predict(model, datamodule.test_dataloader())

if __name__ == "__main__":
    main()