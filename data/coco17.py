# import torchvision
# import torch
# from data.base import BaseTransforms, BaseData
# from torch.utils.data import Dataset
# from PIL import Image
# from datasets import load_dataset
# import os
# import json
# from typing import List, Dict, Any
# import numpy as np 


# # COCO classes (80 classes total)
# COCO_CLASSES = [
#     "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
#     "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
#     "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
#     "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
#     "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
#     "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
#     "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
#     "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
#     "hair drier", "toothbrush"
# ]


# class PlainTransforms(BaseTransforms):
#     def __init__(self):
#         super().__init__()
#         # Use simple transforms for COCO
#         self.train_transform = torchvision.transforms.Compose([
#             torchvision.transforms.Resize((224, 224)),
#             torchvision.transforms.ToTensor(),
#             torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#         ])
#         self.eval_transform = self.train_transform


# class COCO(BaseData):
#     # Class-level cache for datasets
#     _dataset_cache = {}

#     def __init__(self,
#                  dataset_path: str,
#                  transforms: BaseTransforms = None,
#                  val_split: float = 0.0,
#                  seed: int = None,
#                  subset_size: int = None) -> None:  # Add subset_size parameter
#         self.transforms = PlainTransforms() if transforms is None else transforms
#         self.train_transform = self.transforms.train_transform
#         self.eval_transform = self.transforms.eval_transform
#         self.subset_size = None  # Store subset size
#         super().__init__(dataset_path, val_split, seed)

#     @property
#     def num_classes(self):
#         return 80  # COCO has 80 classes

#     def download_datasets(self):
#         print("Downloading/caching COCO datasets...")
#         # Load and cache datasets at class level
#         if 'train' not in COCO._dataset_cache:
#             print("Loading COCO dataset from Hugging Face (split: train)...")
#             print(f"Cache directory: {self.dataset_path}")
#             full_dataset = load_dataset(
#                 "detection-datasets/coco", 
#                 split="train", 
#                 cache_dir=self.dataset_path
#             )
            
#             # Apply subset if specified
#             if self.subset_size is not None:
#                 print(f"Using subset of {self.subset_size} samples from {len(full_dataset)} total")
#                 COCO._dataset_cache['train'] = full_dataset.select(range(min(self.subset_size, len(full_dataset))))
#             else:
#                 COCO._dataset_cache['train'] = full_dataset
#             print(f"Loaded {len(COCO._dataset_cache['train'])} samples from COCO train split")
        
#         if 'val' not in COCO._dataset_cache:
#             print("Loading COCO dataset from Hugging Face (split: val)...")
#             print(f"Cache directory: {self.dataset_path}")
#             COCO._dataset_cache['val'] = load_dataset(
#                 "detection-datasets/coco", 
#                 split="val",  # Changed from "validation" to "val"
#                 cache_dir=self.dataset_path
#             )
#             print(f"Loaded {len(COCO._dataset_cache['val'])} samples from COCO val split")

#     @property
#     def full_train_dataset(self):
#         return _COCO(self.dataset_path, split="train", transform=self.train_transform)

#     @property
#     def full_train_dataset_eval_transforms(self):
#         return _COCO(self.dataset_path, split="train", transform=self.eval_transform)

   
#     @property
#     def test_dataset(self):
#         return _COCO(self.dataset_path, split="val", transform=self.eval_transform)


# class _COCO(Dataset):
#     def __init__(self, root, split, transform=None, target_transform=None):
#         super().__init__()
#         self.root = root
#         self.split = split
#         self.transform = transform
#         self.target_transform = target_transform
        
#         # Use cached dataset instead of loading again
#         split_mapping = {'train': 'train', 'val': 'val'}
#         cache_key = split_mapping[self.split]
        
#         if cache_key not in COCO._dataset_cache:
#             # This should not happen if download_datasets was called first
#             print(f"Warning: Dataset {cache_key} not found in cache, loading now...")
#             print(f"Cache directory: {root}")
#             COCO._dataset_cache[cache_key] = load_dataset(
#                 "detection-datasets/coco", 
#                 split=cache_key,  # Use cache_key directly since it's already correct
#                 cache_dir=root
#             )
        
#         self.ds = COCO._dataset_cache[cache_key]

#     def __len__(self):
#         return len(self.ds)

#     def __getitem__(self, index):
#         data = self.ds[index]
#         img = data['image']
        
#         # Convert COCO annotations to multi-label format
#         objects = data['objects']
#         categories = objects['category']
        
#         # Create multi-label target vector
#         target = torch.zeros(80)  # 80 COCO classes
#         for cat_id in categories:
#             if 0 <= cat_id < 80:  # Ensure valid category ID
#                 target[cat_id] = 1.0

#         if self.transform:
#             img = self.transform(img)
#         if self.target_transform:
#             target = self.target_transform(target)
            
#         return img, target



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

# --- CORRECTED: ADDED MAPPING ---
# COCO's original category IDs are not continuous (1, 2, ..., 90 with gaps).
# This dictionary maps the original sparse IDs to continuous indices (0, 1, ..., 79).
COCO_ID_TO_IDX = {
    1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9,
    11: 10, 13: 11, 14: 12, 15: 13, 16: 14, 17: 15, 18: 16, 19: 17, 20: 18, 21: 19,
    22: 20, 23: 21, 24: 22, 25: 23, 27: 24, 28: 25, 31: 26, 32: 27, 33: 28, 34: 29,
    35: 30, 36: 31, 37: 32, 38: 33, 39: 34, 40: 35, 41: 36, 42: 37, 43: 38, 44: 39,
    46: 40, 47: 41, 48: 42, 49: 43, 50: 44, 51: 45, 52: 46, 53: 47, 54: 48, 55: 49,
    56: 50, 57: 51, 58: 52, 59: 53, 60: 54, 61: 55, 62: 56, 63: 57, 64: 58, 65: 59,
    67: 60, 70: 61, 72: 62, 73: 63, 74: 64, 75: 65, 76: 66, 77: 67, 78: 68, 79: 69,
    80: 70, 81: 71, 82: 72, 84: 73, 85: 74, 86: 75, 87: 76, 88: 77, 89: 78, 90: 79
}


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


class COCO17(BaseData):
    _dataset_cache = {}

    def __init__(self,
                 dataset_path: str,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None,
                 subset_size: int = None) -> None:
        self.transforms = PlainTransforms() if transforms is None else transforms
        self.train_transform = self.transforms.train_transform
        self.eval_transform = self.transforms.eval_transform
        self.subset_size = subset_size
        super().__init__(dataset_path, val_split, seed)

    @property
    def num_classes(self):
        return 80

    def download_datasets(self):
        print("Downloading/caching COCO datasets...")
        if 'train' not in COCO17._dataset_cache:
            print("Loading COCO dataset from Hugging Face (split: train)...")
            full_dataset = load_dataset(
                "detection-datasets/coco", 
                split="train", 
                cache_dir=self.dataset_path
            )
            
            if self.subset_size is not None:
                print(f"Using subset of {self.subset_size} samples from {len(full_dataset)} total")
                COCO17._dataset_cache['train'] = full_dataset.select(range(min(self.subset_size, len(full_dataset))))
            else:
                COCO17._dataset_cache['train'] = full_dataset
            print(f"Loaded {len(COCO17._dataset_cache['train'])} samples from COCO train split")
        
        if 'val' not in COCO17._dataset_cache:
            print("Loading COCO dataset from Hugging Face (split: val)...")
            COCO17._dataset_cache['val'] = load_dataset(
                "detection-datasets/coco", 
                split="val",
                cache_dir=self.dataset_path
            )
            print(f"Loaded {len(COCO17._dataset_cache['val'])} samples from COCO val split")

    @property
    def full_train_dataset(self):
        return _COCO17(self.dataset_path, split="train", transform=self.train_transform)

    @property
    def full_train_dataset_eval_transforms(self):
        return _COCO17(self.dataset_path, split="train", transform=self.eval_transform)
   
    @property
    def test_dataset(self):
        return _COCO17(self.dataset_path, split="val", transform=self.eval_transform)


class _COCO17(Dataset):
    def __init__(self, root, split, transform=None, target_transform=None):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        
        split_mapping = {'train': 'train', 'val': 'val'}
        cache_key = split_mapping.get(self.split)
        
        if cache_key not in COCO17._dataset_cache:
            print(f"Warning: Dataset '{cache_key}' not found in cache. This should be pre-loaded by the COCO data module.")
            # Fallback loading (optional, but good for robustness)
            COCO17._dataset_cache[cache_key] = load_dataset("detection-datasets/coco", split=cache_key, cache_dir=root)
        
        self.ds = COCO17._dataset_cache[cache_key]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        data = self.ds[index]
        img = data['image'].convert("RGB")
        
        objects = data['objects']
        categories = objects['category']
        
        target = torch.zeros(80, dtype=torch.float32)
        for cat_id in categories:
            if cat_id in COCO_ID_TO_IDX:
                class_index = COCO_ID_TO_IDX[cat_id]
                target[class_index] = 1.0

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)
            
        return img, target