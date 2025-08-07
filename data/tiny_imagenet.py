from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import os
from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms


class TinyImageNet(BaseData):
    """Tiny ImageNet dataset for image classification"""
    
    def __init__(self,
                 dataset,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None) -> None:
        self.dataset = dataset
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        super().__init__(dataset, val_split, seed)

    @property
    def num_classes(self):
        # Tiny ImageNet has 200 classes
        return 200

    def download_datasets(self):
        pass

    @property
    def full_train_dataset(self):
        return _TinyImageNetDataset(
            dataset=self.dataset,
            split="train",
            transform=self.train_transform
        )

    @property
    def full_train_dataset_eval_transforms(self):
        return _TinyImageNetDataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform
        )

    @property
    def test_dataset(self):
        return _TinyImageNetDataset(
            dataset=self.dataset,
            split="valid",  # Tiny ImageNet uses "valid" as test split
            transform=self.eval_transform
        )


class _TinyImageNetDataset(Dataset):
    """Internal Tiny ImageNet dataset wrapper"""
    
    def __init__(self, dataset, split: str = "train", transform=None):
        self.split = split
        self.transform = transform
        
        # Handle the dataset splits
        if isinstance(dataset, dict) and split in dataset:
            self.dataset = dataset[split]
        else:
            # If dataset is not already split, use the appropriate split
            self.dataset = dataset[split]
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        input = self.dataset[idx]["image"]  # PIL Image
        y = self.dataset[idx]["label"]  # Tiny ImageNet uses "label" for labels

        if self.transform is not None: 
            input = self.transform(input)
        
        return input, y