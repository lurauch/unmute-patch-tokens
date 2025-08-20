import torch 
import torch.nn as nn
import lightning as L 
from abc import ABC, abstractmethod
from lightning.pytorch.utilities.rank_zero import rank_zero_warn
from torchmetrics import Accuracy

class FeatureClassifier(L.LightningModule, ABC):
    """Base class for Lightning classifiers using pre-extracted features."""
    
    def __init__(self, 
                 head: nn.Module,
                 criterion: nn.Module = nn.CrossEntropyLoss(),
                 optimizer: torch.optim.Optimizer = None, 
                 lr_scheduler: str = None,
                 train_metrics: dict = None, 
                 val_metrics: dict = None,
                 scheduler_interval: str = "step",
                 use_patch_features: bool = False,
                 orthogonality_loss: bool = False):
        
        super().__init__()
        # ignore nn.Module attributes to avoid checkpointing warnings
        self.save_hyperparameters(ignore=['head', 'criterion', 'train_metrics', 'val_metrics'])

        self.head = head 
        self.criterion = criterion 
        self.optimizer = optimizer 
        self.lr_scheduler = lr_scheduler
        self.scheduler_interval = scheduler_interval
        self.use_patch_features = use_patch_features
        self.train_metrics = train_metrics
        self.val_metrics = val_metrics
        self.orthogonality_loss = orthogonality_loss

    
    def forward(self, batch):
        if isinstance(batch, dict):
            cls_features = batch['cls_features'] if 'cls_features' in batch else None
            patch_features = batch['patch_features'] if self.use_patch_features else None

            if self.use_patch_features and patch_features is not None and self.head.__class__.__name__ == "Linear":
                features = patch_features.view(patch_features.size(0), -1) # for linear concat
            
            elif self.use_patch_features and patch_features is not None:
                features = patch_features
                B, C, H, W = patch_features.shape
                x_patch = patch_features.permute(0, 2, 3, 1).reshape(B, H*W, C)
                z_f = x_patch - cls_features.unsqueeze(1)
                features = z_f.permute(0, 2, 1).reshape(B, C, H, W)  

            else:
                features = cls_features
        else:
            features = batch
        
        return self.head(features)
    
    def training_step(self, batch, batch_idx):
        features, labels = batch
        logits = self.forward(features)
        if labels.dim() > 1 and labels.shape[-1] > 1:
            labels = labels.float()
        else: #multiclass
            if labels.dim() > 1: 
                labels = labels.squeeze()
            labels = labels.long()
        loss = self.criterion(logits, labels)
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)

        if self.orthogonality_loss:
            orthogonality_loss = self.calculate_orthogonality_loss()
            self.log('train_orthogonality_loss', orthogonality_loss, on_step=False, on_epoch=True, prog_bar=True)
            loss = loss + orthogonality_loss

        return loss
    
    def validation_step(self, batch, batch_idx):
        # Handle both dict and tuple batch formats
        if isinstance(batch, dict):
            features = batch
            labels = batch["label"] if "label" in batch else batch.get("labels")
        else:
            features, labels = batch
        
        logits = self.forward(features)
        
        # Handle label formatting
        if labels.dim() > 1 and labels.shape[-1] > 1:
            labels = labels.float()
        else: # multiclass
            if labels.dim() > 1: 
                labels = labels.squeeze()
            labels = labels.long()

        loss = self.criterion(logits, labels)

        # Update metrics directly (don't accumulate raw predictions)
        if isinstance(self.val_metrics, dict):
            # Handle multiple metrics
            for metric_name, metric_fn in self.val_metrics.items():
                # Ensure metric is on the same device as inputs
                metric_fn = metric_fn.to(logits.device)
                try:
                    metric_fn.update(logits, labels)
                except:
                    # fallback for metrics that need different label types
                    try:
                        metric_fn.update(logits, labels.float())
                    except:
                        metric_fn.update(logits, labels.long())
        elif self.val_metrics is not None:
            # handle single metric (backward compatibility)
            # Ensure metric is on the same device as inputs
            self.val_metrics = self.val_metrics.to(logits.device)
            try:
                self.val_metrics.update(logits, labels)
            except:
                try:
                    self.val_metrics.update(logits, labels.float())
                except:
                    self.val_metrics.update(logits, labels.long())

        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss

    def on_validation_epoch_end(self):
        if isinstance(self.val_metrics, dict):
            # Handle multiple metrics
            for metric_name, metric_fn in self.val_metrics.items():
                metric_value = metric_fn.compute()
                
                # log only map with progress bar
                prog_bar = (metric_name == "map")
                self.log(f"val_{metric_name}", metric_value, on_step=False, on_epoch=True, prog_bar=prog_bar)
                
                # Reset metric for next epoch
                metric_fn.reset()
        
        elif self.val_metrics is not None:
            # handle single metric (backward compatibility)
            metric_value = self.val_metrics.compute()
            
            # Determine metric name based on type or default
            if hasattr(self.val_metrics, '__class__'):
                metric_name = f"val_{self.val_metrics.__class__.__name__.lower()}"
            else:
                metric_name = "val_metric"
                
            self.log(metric_name, metric_value, on_step=False, on_epoch=True, prog_bar=True)

            if not self.trainer.enable_progress_bar:
                self.print(f"epoch={self.current_epoch} {metric_name}={float(metric_value):.4f}")
            
            # Reset metric for next epoch
            self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        features, labels = batch
        logits = self.forward(features)
        loss = self.criterion(logits, labels)
        
        acc = (logits.argmax(dim=1) == labels).float().mean()
        
        self.log('test_loss', loss)
        self.log('test_acc', acc)
        
        return loss
    
    def configure_optimizers(self):
        if self.optimizer is None: 
            self.optimizer = torch.optim.AdamW(
                self.parameters(), 
                lr=0.01,
                weight_decay=0.0005 
            )
            rank_zero_warn("No optimizer provided. Using default AdamW optimizer with lr=0.01 and weight_decay=0.0005")

        if self.lr_scheduler is None:
            return self.optimizer
        elif self.lr_scheduler == "CosineAnnealingLR":
            total_steps = self.trainer.estimated_stepping_batches
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=0.0001
            )
        else:
            raise NotImplementedError(f"LR Scheduler {self.lr_scheduler} not implemented")

        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": self.lr_scheduler,
                "interval": self.scheduler_interval,
                "frequency": 1
            }
        }

    def calculate_orthogonality_loss(self) -> torch.Tensor:

        orthogonalities = self.head.get_prototype_orthogonalities()
        orthogonality_loss = torch.norm(orthogonalities)

        # Normalize the orthogonality loss by the number of elements
        normalized_orthogonality_loss = orthogonality_loss / orthogonalities.numel()

        return normalized_orthogonality_loss
