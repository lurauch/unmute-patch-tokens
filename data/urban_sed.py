from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import os
import soundfile as sf
from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
from data.utils import extract_waveform

class URBANSED(BaseData):
    """Urban SED dataset for audio classification"""
    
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
        # Urban SED has 10 classes
        return 10

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _URBANSEDDataset(
            dataset=self.dataset,
            split="train",
            transform=self.train_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    @property
    def train_dataset_eval_transforms(self):
        return _URBANSEDDataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )
    
    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _URBANSEDDataset(
            dataset=self.dataset,
            split="validation",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    @property
    def test_dataset(self):
        return _URBANSEDDataset(
            dataset=self.dataset,
            split="test",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg
        )

    
class _URBANSEDDataset(Dataset):
    """Internal Urban SED dataset wrapper"""
    
    def __init__(self, dataset, split: str = "train", transform=None, fallback_ffmpeg: bool = False):
        self.split = split
        self.transform = transform
        self.fallback_ffmpeg = fallback_ffmpeg
        # Load the dataset
        self.dataset = dataset[split]
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        audio_data = self.dataset[idx]["audio"]
        
        if self.fallback_ffmpeg:
            # On cluster: HF falls back to older format when TorchCodec fails
            # Returns dict: {"array": waveform_data, "sampling_rate": sr}
            if isinstance(audio_data, dict) and "array" in audio_data:
                input = audio_data["array"]
            else:
                # If still returns TorchCodec object, extract manually
                input = extract_waveform(audio_data)
        else:
            # On workstation: HF uses TorchCodec successfully
            input = audio_data.get_all_samples().data #shape: 1,16_000
        
        y = self.dataset[idx]["labels"]

        if self.transform is not None: 
            input = self.transform(input)
        
        return input, y.long()