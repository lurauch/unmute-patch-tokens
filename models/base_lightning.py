import torch 
import torch.nn as nn
import lightning as L 
from abc import ABC, abstractmethod

class BaseLightningClassifier(L.LightningModule, ABC):
    """Base class for Lightning classifiers using pre-extracted features."""
    
    def __init__(self, 
                 num_classes, 
                 learning_rate=1e-3, 
                 weight_decay=1e-4,
                 use_patch_features=False):
        super().__init__()
        self.save_hyperparameters()
        
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_patch_features = use_patch_features
        
        self.criterion = nn.CrossEntropyLoss()
        self.head = self._build_head()
        
    @abstractmethod
    def _build_head(self):
        """Build the classification head. Must be implemented by subclasses."""
        pass
    
    def forward(self, batch):
        if isinstance(batch, dict):
            # Handle FeatureDataset format
            cls_features = batch['cls_features']
            patch_features = batch['patch_features'] if self.use_patch_features else None
            
            if self.use_patch_features and patch_features is not None:
                # Flatten patch features: [B, C, H, W] -> [B, C*H*W]
                patch_features = patch_features.flatten(1)
                # Concatenate cls and patch features
                features = torch.cat([cls_features, patch_features], dim=1)
            else:
                features = cls_features
        else:
            # Handle simple tensor format
            features = batch
            
        return self.head(features)
    
    def training_step(self, batch, batch_idx):
        features, labels = batch
        logits = self.forward(features)
        loss = self.criterion(logits, labels)
        
        acc = (logits.argmax(dim=1) == labels).float().mean()
        
        self.log('train_loss', loss)
        self.log('train_acc', acc)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        features, labels = batch
        logits = self.forward(features)
        loss = self.criterion(logits, labels)
        
        acc = (logits.argmax(dim=1) == labels).float().mean()
        
        self.log('val_loss', loss)
        self.log('val_acc', acc)
        
        return loss
    
    def test_step(self, batch, batch_idx):
        features, labels = batch
        logits = self.forward(features)
        loss = self.criterion(logits, labels)
        
        acc = (logits.argmax(dim=1) == labels).float().mean()
        
        self.log('test_loss', loss)
        self.log('test_acc', acc)
        
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=self.learning_rate, 
            weight_decay=self.weight_decay
        )
        return optimizer