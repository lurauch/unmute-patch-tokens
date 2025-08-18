from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import os
import soundfile as sf
from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms


class ESC50(BaseData):
    """ESC50 dataset for audio classification"""
    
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
        # ESC50 has 50 classes
        return 50

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _ESC50Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.train_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _ESC50Dataset(
            dataset=self.dataset,
            split="validation",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    @property
    def train_dataset_eval_transforms(self):
        return _ESC50Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    @property
    def test_dataset(self):
        return _ESC50Dataset(
            dataset=self.dataset,
            split="test",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )


class _ESC50Dataset(Dataset):
    """Internal ESC50 dataset wrapper"""
    
    def __init__(self, dataset, split: str = "train", transform=None, fallback_ffmpeg: bool = False):
        self.split = split
        self.transform = transform
        self.fallback_ffmpeg = fallback_ffmpeg
        
        # If dataset is already split (has train/test keys), use the appropriate split
        if isinstance(dataset, dict) and split in dataset:
            self.dataset = dataset[split]
        else:
            # Legacy: Load the dataset and filter based on fold for test split
            if split == "test":
                # Filter for fold == 5 for test dataset
                self.dataset = dataset["train"].filter(lambda x: x["fold"] == 5)
            else:
                # For train split, use everything except fold == 5
                self.dataset = dataset["train"].filter(lambda x: x["fold"] != 5)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        input = self.dataset[idx]["audio"].get_all_samples().data #hf 4.0.0
        y = self.dataset[idx]["target"]  # ESC50 uses "target" for labels

        if y.dim() > 1:
            y = y.squeeze()
   

        if self.transform is not None: 
            input = self.transform(input)
        
        return input, y