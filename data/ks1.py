from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import os
import soundfile as sf
from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms


class KS1(BaseData):
    """KS1 dataset for audio classification"""
    
    def __init__(self,
                 dataset,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None,
                 fallback_ffmpeg: bool = False) -> None:
        self.dataset = dataset
        self.fallback_ffmpeg = fallback_ffmpeg
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        super().__init__(dataset, val_split, seed)

    @property
    def num_classes(self):
        # KS1 has 12 classes
        return 12

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.train_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )
    
    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _KS1Dataset(
            dataset=self.dataset,
            split="validation",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    @property
    def train_dataset_eval_transforms(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    @property
    def test_dataset(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="test",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )


class _KS1Dataset(Dataset):
    """Internal ESC50 dataset wrapper"""
    
    def __init__(self, dataset, split: str = "train", transform=None, fallback_ffmpeg: bool = False):
        self.split = split
        self.transform = transform
        self.fallback_ffmpeg = fallback_ffmpeg
        self.dataset = dataset[split]
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        input = self.dataset[idx]["audio"].get_all_samples().data #hf 4.0.0
        y = self.dataset[idx]["label"]  # KS1 uses "label" for labels

        if y.dim() > 1:
            y = y.squeeze()
   

        if self.transform is not None: 
            input = self.transform(input)
        
        return input, y