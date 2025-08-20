from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import os
from data.utils import extract_birdset
import random

def _rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.dim() == 2:
        x = x.squeeze(0)
    return torch.sqrt(torch.mean(x.float() * x.float()) + eps)

def _rms_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    r = _rms(x, eps)
    return x / (r + eps)

def _roll_random_rng(x: torch.Tensor, rng: random.Random) -> torch.Tensor:
    # x: [1, T] or [T]
    if x.dim() == 2:
        T = x.size(1)
        shift = rng.randrange(T) if T > 0 else 0
        if shift:
            x = torch.roll(x, shifts=shift, dims=1)
        return x
    else:
        T = x.size(0)
        shift = rng.randrange(T) if T > 0 else 0
        if shift:
            x = torch.roll(x, shifts=shift, dims=0)
        return x

class HSN(BaseData):
    """HSN dataset for audio classification"""
    
    def __init__(self,
                 dataset,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None,
                 fallback_ffmpeg: bool = False,
                 target_sr: int = 16_000,
                 train_window_s: float = 5.0,
                 mix_augment: dict = None,
                 replications: int = 1) -> None:  # added
        self.dataset = dataset
        self.fallback_ffmpeg = fallback_ffmpeg
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        self.target_sr = int(target_sr)
        self.train_window_s = float(train_window_s)
        self.mix_augment = mix_augment
        self.replications = int(replications) if replications is not None else 1
        self.base_seed = 0 if seed is None else int(seed)
        super().__init__(dataset, val_split, seed)

    @property
    def num_classes(self):
        return 21

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _HSNDataset(
            dataset=self.dataset,
            split="train",
            transform=self.train_transform,
            target_sr=self.target_sr,
            train_window_s=self.train_window_s,
            mix_augment=self.mix_augment,
            replications=self.replications,
            base_seed=self.base_seed,
        )

    @property
    def train_dataset_eval_transforms(self):
        return _HSNDataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform,
            target_sr=self.target_sr,
            train_window_s=self.train_window_s,
            mix_augment=None,
            replications=1,
            base_seed=self.base_seed,
        )

    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _HSNDataset(
            dataset=self.dataset,
            split="validation",
            transform=self.eval_transform,
            target_sr=self.target_sr,
            train_window_s=self.train_window_s,
            mix_augment=None,
            replications=1,
            base_seed=self.base_seed,
        )

    @property
    def test_dataset(self):
        return _HSNDataset(
            dataset=self.dataset,
            split="test",
            transform=self.eval_transform,
            target_sr=self.target_sr,
            train_window_s=self.train_window_s,
            mix_augment=None,
            replications=1,
            base_seed=self.base_seed,
        )
    
class _HSNDataset(Dataset):
    """Internal HSN dataset wrapper"""
    
    def __init__(self, dataset, split: str = "train", transform=None,
                 target_sr: int = 16_000, train_window_s: float = 5.0,
                 mix_augment: dict = None,
                 replications: int = 1,
                 base_seed: int = 0):
        self.split = split
        self.transform = transform
        self.dataset = dataset[split]
        self.target_sr = int(target_sr)
        self.train_window_s = float(train_window_s)
        self.mix_augment = mix_augment
        self.replications = int(replications) if replications is not None else 1
        self.base_seed = int(base_seed)

        self._base_len = len(self.dataset)

    def __len__(self):
        if self.split == "train":
            return self._base_len * self.replications
        return self._base_len
    
    def __getitem__(self, idx):
        if self.split == "train":
            base_idx = idx % self._base_len
            replica_id = idx // self._base_len
            ex = self.dataset[base_idx]
        else:
            ex = self.dataset[idx]

        filepath = ex["filepath"]
        y = ex["labels"]

        if self.split == "train":
            event = ex.get("detected_events", None)
            x = extract_birdset(
                filepath,
                target_sr=self.target_sr,
                mode="train",
                window_s=self.train_window_s,
                event=event,
            )

            # deterministic RNG for this (base_idx, replica_id)
            seed_val = (self.base_seed ^ (base_idx * 1_000_003) ^ (replica_id * 2_000_033)) & 0x7FFFFFFF
            rng = random.Random(seed_val)

            if self.mix_augment and self.mix_augment.get("enabled", False):
                if rng.random() < float(self.mix_augment.get("p", 0.5)):
                    min_snr = float(self.mix_augment.get("min_snr_in_db", 0.0))
                    max_snr = float(self.mix_augment.get("max_snr_in_db", 5.0))
                    max_samples = int(self.mix_augment.get("max_samples", 1))
                    do_roll = bool(self.mix_augment.get("roll", True))
                    mix_target_mode = str(self.mix_augment.get("mix_target", "union"))

                    n_mixes = rng.randint(1, max_samples)
                    for _ in range(n_mixes):
                        # pick a different sample
                        j = rng.randrange(self._base_len)
                        if j == base_idx and self._base_len > 1:
                            j = (j + 1) % self._base_len
                        ex_bg = self.dataset[j]
                        filepath_bg = ex_bg["filepath"]
                        event_bg = ex_bg.get("detected_events", None)

                        bg = extract_birdset(
                            filepath_bg,
                            target_sr=self.target_sr,
                            mode="train",
                            window_s=self.train_window_s,
                            event=event_bg,
                        )  # [1, T]

                        if do_roll:
                            bg = _roll_random_rng(bg, rng)

                        # scale background to target SNR wrt current x
                        snr_db = rng.uniform(min_snr, max_snr)
                        sig_rms = _rms(x)
                        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                        bg_scaled = _rms_normalize(bg) * noise_rms
                        x = x + bg_scaled

                        # multilabel union or keep original
                        if mix_target_mode == "union":
                            y = torch.maximum(y, ex_bg["labels"])
                        elif mix_target_mode == "original":
                            pass
                        else:
                            raise ValueError("mix_target must be 'union' or 'original'")
        else:
            x = extract_birdset(
                filepath,
                target_sr=self.target_sr,
                mode="test",
            )

        if self.transform is not None: 
            x = self.transform(x)
        
        return x, y.long()