import torchvision
import torch
from data.base import BaseTransforms, BaseData
from torch.utils.data import Dataset
from PIL import Image
from datasets import load_dataset
import os
import json
from typing import List, Dict, Any
import numpy as np 


# COCO classes (80 classes total)
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]


class PlainTransforms(BaseTransforms):
    def __init__(self):
        super().__init__()
        # Use simple transforms for COCO
        self.train_transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.eval_transform = self.train_transform


class COCO(BaseData):
    # Class-level cache for datasets
    _dataset_cache = {}

    def __init__(self,
                 dataset_path: str,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None,
                 subset_size: int = None) -> None:  # Add subset_size parameter
        self.transforms = PlainTransforms() if transforms is None else transforms
        self.train_transform = self.transforms.train_transform
        self.eval_transform = self.transforms.eval_transform
        self.subset_size = 10_000  # Store subset size
        super().__init__(dataset_path, val_split, seed)

    @property
    def num_classes(self):
        return 80  # COCO has 80 classes

    def download_datasets(self):
        print("Downloading/caching COCO datasets...")
        # Load and cache datasets at class level
        if 'train' not in COCO._dataset_cache:
            print("Loading COCO dataset from Hugging Face (split: train)...")
            print(f"Cache directory: {self.dataset_path}")
            full_dataset = load_dataset(
                "detection-datasets/coco", 
                split="train", 
                cache_dir=self.dataset_path
            )
            
            # Apply subset if specified
            if self.subset_size is not None:
                print(f"Using subset of {self.subset_size} samples from {len(full_dataset)} total")
                COCO._dataset_cache['train'] = full_dataset.select(range(min(self.subset_size, len(full_dataset))))
            else:
                COCO._dataset_cache['train'] = full_dataset
            print(f"Loaded {len(COCO._dataset_cache['train'])} samples from COCO train split")
        
        if 'val' not in COCO._dataset_cache:
            print("Loading COCO dataset from Hugging Face (split: val)...")
            print(f"Cache directory: {self.dataset_path}")
            COCO._dataset_cache['val'] = load_dataset(
                "detection-datasets/coco", 
                split="val",  # Changed from "validation" to "val"
                cache_dir=self.dataset_path
            )
            print(f"Loaded {len(COCO._dataset_cache['val'])} samples from COCO val split")

    @property
    def full_train_dataset(self):
        return _COCO(self.dataset_path, split="train", transform=self.train_transform)

    @property
    def full_train_dataset_eval_transforms(self):
        return _COCO(self.dataset_path, split="train", transform=self.eval_transform)

   
    @property
    def test_dataset(self):
        return _COCO(self.dataset_path, split="val", transform=self.eval_transform)


class _COCO(Dataset):
    def __init__(self, root, split, transform=None, target_transform=None):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        
        # Use cached dataset instead of loading again
        split_mapping = {'train': 'train', 'val': 'val'}
        cache_key = split_mapping[self.split]
        
        if cache_key not in COCO._dataset_cache:
            # This should not happen if download_datasets was called first
            print(f"Warning: Dataset {cache_key} not found in cache, loading now...")
            print(f"Cache directory: {root}")
            COCO._dataset_cache[cache_key] = load_dataset(
                "detection-datasets/coco", 
                split=cache_key,  # Use cache_key directly since it's already correct
                cache_dir=root
            )
        
        self.ds = COCO._dataset_cache[cache_key]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        data = self.ds[index]
        img = data['image']
        
        # Convert COCO annotations to multi-label format
        objects = data['objects']
        categories = objects['category']
        
        # Create multi-label target vector
        target = torch.zeros(80)  # 80 COCO classes
        for cat_id in categories:
            if 0 <= cat_id < 80:  # Ensure valid category ID
                target[cat_id] = 1.0

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)
            
        return img, target