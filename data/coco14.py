import torch
from data.base import BaseTransforms, BaseData
from torch.utils.data import Dataset
from datasets import load_dataset
from pycocotools.coco import COCO
import os 

# class COCO14(BaseData):
#     def __init__(self,
#                  dataset_path: str,
#                  transforms: BaseTransforms = None,
#                  val_split: float = 0.0,
#                  seed: int = None,
#                  subset_size: int = None) -> None:
#         self.transforms = PlainTransforms() if transforms is None else transforms
#         self.train_transform = self.transforms.train_transform
#         self.eval_transform = self.transforms.eval_transform
#         self.subset_size = subset_size
#         super().__init__(dataset_path, val_split, seed)

#     @property
#     def num_classes(self):
#         return 80

#     def download_datasets(self):
#         _COCO14(self.dataset_path, split="train")
#         _COCO14(self.dataset_path, split="validation")

#     @property
#     def train_dataset(self):
#         return _COCO14(self.dataset_path, split="train", transform=self.train_transform)

#     @property
#     def train_dataset_eval_transforms(self):
#         return _COCO14(self.dataset_path, split="train", transform=self.eval_transform)

#     @property
#     def test_dataset(self):
#         return _COCO14(self.dataset_path, split="validation", transform=self.eval_transform)


# class _COCO14(Dataset):
#     _ds_cache = {}
#     _coco_cache = {}
    
#     def __init__(self, path, split, transform=None, target_transform=None):
#         super().__init__()
#         self.path = path
#         self.split = split
#         self.transform = transform
#         self.target_transform = target_transform

#         if self.split not in self._ds_cache:
#             print(f"Loading COCO14 dataset from Hugging Face (split: {self.split})")
#             self._ds_cache[self.split] = load_dataset(
#                 "AbdoTW/COCO_2014", 
#                 split=self.split, 
#                 trust_remote_code=True,
#                 cache_dir=path,
#                 num_proc=8
#             )
#             print(f"Loaded {len(self._ds_cache[self.split])} samples from COCO14 {self.split} split")

#         self.ds = self._ds_cache[self.split]

#         if self.split in self._coco_cache:
#             self.coco, self.filename2id, self.imgid2labels = self._coco_cache[self.split]
#         else:
#             ann_file = os.path.join(path, "annotations",
#                                     f"instances_{split}2014.json")
#             coco = COCO(ann_file)

#             filename2id = {img["file_name"]: img["id"]
#                            for img in coco.dataset["images"]}

#             imgid2labels = {img_id: [ann["category_id"] for ann in anns]
#                             for img_id, anns in coco.imgToAnns.items()}

#             self._coco_cache[split] = (coco, filename2id, imgid2labels)
#             self.coco, self.filename2id, self.imgid2labels = \
#                 coco, filename2id, imgid2labels

#     def __len__(self):
#         return len(self.ds)

#     def __getitem__(self, index):
#         data = self.ds[index]
#         img = data['image'].convert("RGB")
        
#         objects = data['objects']
#         categories = objects['category']
        
#         target = torch.zeros(80, dtype=torch.float32)
#         for cat_id in categories:
#             if cat_id in COCO14_ID_TO_IDX:
#                 class_index = COCO14_ID_TO_IDX[cat_id]
#                 target[class_index] = 1.0

#         if self.transform:
#             img = self.transform(img)
#         if self.target_transform:
#             target = self.target_transform(target)
            
#         return img, target

import os
from typing import Optional

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from pycocotools.coco import COCO

from data.base import BaseData, BaseTransforms

COCO14_ID_TO_IDX = {
     1: 0,   2: 1,   3: 2,   4: 3,   5: 4,   6: 5,   7: 6,   8: 7,   9: 8,  10: 9,
    11:10,  13:11,  14:12,  15:13,  16:14,  17:15,  18:16,  19:17,  20:18,  21:19,
    22:20,  23:21,  24:22,  25:23,  27:24,  28:25,  31:26,  32:27,  33:28,  34:29,
    35:30,  36:31,  37:32,  38:33,  39:34,  40:35,  41:36,  42:37,  43:38,  44:39,
    46:40,  47:41,  48:42,  49:43,  50:44,  51:45,  52:46,  53:47,  54:48,  55:49,
    56:50,  57:51,  58:52,  59:53,  60:54,  61:55,  62:56,  63:57,  64:58,  65:59,
    67:60,  70:61,  72:62,  73:63,  74:64,  75:65,  76:66,  77:67,  78:68,  79:69,
    80:70,  81:71,  82:72,  84:73,  85:74,  86:75,  87:76,  88:77,  89:78,  90:79
}

class COCO14(BaseData):

    def __init__(
        self,
        dataset_path: str,
        transforms: Optional[BaseTransforms] = None,
        val_split: float = 0.0,
        subset_size: Optional[int] = None,
    ):
        self.dataset_path = dataset_path
        self.val_split = val_split
        self.subset_size = subset_size

        self.transforms = None if transforms is None else transforms
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None

        self._full_train_dataset = _COCO14(
            path=dataset_path,
            split="train",
            transform=self.train_transform,
        )
        if subset_size:                           
            self._full_train_dataset = torch.utils.data.Subset(
                self._full_train_dataset,
                list(range(min(subset_size, len(self._full_train_dataset)))))

        self._full_train_dataset_eval_transforms = _COCO14(
            path=dataset_path,
            split="train",
            transform=self.eval_transform,
        )
        if subset_size:  
            self._full_train_dataset_eval_transforms = torch.utils.data.Subset(
                self._full_train_dataset_eval_transforms,
                list(range(min(subset_size, len(self._full_train_dataset_eval_transforms)))))

        self._test_dataset = _COCO14(
            path=dataset_path,
            split="validation",
            transform=self.eval_transform,
        )

        super().__init__(dataset_path, val_split)

    @property
    def num_classes(self):
        return 80

    def download_datasets(self):
        # Datasets are downloaded automatically when _COCO14 is instantiated
        pass

    @property
    def full_train_dataset(self):
        return self._full_train_dataset

    @property
    def full_train_dataset_eval_transforms(self):
        return self._full_train_dataset_eval_transforms

    @property
    def test_dataset(self):
        return self._test_dataset


# class _COCO14(Dataset):

#     # _hf_cache   = {}   
#     # _coco_cache = {}   

#     _SPLIT2JSON = {        
#         "train":      "instances_train2014.json",
#         "validation": "instances_validation2014.json",
#     }

#     def __init__(self, path, split, transform=None, target_transform=None):
#         super().__init__()
#         self.zero_counter = 0 
#         self.transform = transform
#         self.target_transform = target_transform

#         self._hf_cache = {}
#         self._coco_cache = {}

#         if split in self._hf_cache:
#             self.ds = self._hf_cache[split]
#         else:
#             print(f"Loading COCO 2014 ({split})")
#             ds = load_dataset(
#                 "AbdoTW/COCO_2014",
#                 split=split,
#                 cache_dir=path,
#                 num_proc=8,
#             )
#             self._hf_cache[split] = ds
#             self.ds = ds
#             print(f"Number of samples: {len(self.ds)}")


#         if split in self._coco_cache:
#             self.coco, self.imgid2labels = self._coco_cache[split]
#         else:
#             ann_file = os.path.join(path, "annotations", self._SPLIT2JSON[split])
#             if not os.path.isfile(ann_file):
#                 raise FileNotFoundError(
#                     f"{ann_file} not found. "
#                     "Did you run the COCO download script?"
#                 )
#             coco = COCO(ann_file)

#             imgid2labels = {img_id: [a["category_id"] for a in anns]
#                             for img_id, anns in coco.imgToAnns.items()}

#             self._coco_cache[split] = (coco, imgid2labels)
#             self.coco, self.imgid2labels = coco, imgid2labels

#     def __len__(self):
#         return len(self.ds)

#     def __getitem__(self, idx):
#         row  = self.ds[idx]
#         img  = row["image"].convert("RGB")
#         img_id = row["id"]                        

#         target = torch.zeros(80, dtype=torch.float32)
#         for cid in self.imgid2labels.get(img_id, []):
#             target[COCO14_ID_TO_IDX[cid]] = 1.0

#             if target.sum() == 0:
#                 print(f"No labels found for image ID: {img_id}")
#                 self.zero_counter += 1
#         print(f"Zero counter: {self.zero_counter}")


#         if self.transform:
#             img = self.transform(img)
#         if self.target_transform:
#             target = self.target_transform(target)
#         return img, target


class _COCO14(Dataset):
    _SPLIT2JSON = {
        "train":      "instances_train2014.json",
        "validation": "instances_validation2014.json",
    }
    _hf_cache, _coco_cache = {}, {}          # share across instances

    def __init__(self, path, split, transform=None, target_transform=None):
        super().__init__()
        self.transform, self.target_transform = transform, target_transform

        if split not in self._hf_cache:
            self._hf_cache[split] = load_dataset(
                "AbdoTW/COCO_2014", split=split, cache_dir=path,
                num_proc=min(8, os.cpu_count()),
            )
        ds = self._hf_cache[split]

        if split not in self._coco_cache:
            ann_file = os.path.join(path, "annotations",
                                    self._SPLIT2JSON[split])
            coco = COCO(ann_file)
            # list of *image ids* that truly have at least one annotation
            ids_with_gt = {img_id for img_id, anns in coco.imgToAnns.items()
                           if len(anns)}
            self._coco_cache[split] = (coco, ids_with_gt)
        coco, ids_with_gt = self._coco_cache[split]

        # drop blank images 
        print(f"Filtering {len(ds)} images with at least one label to have {len(ids_with_gt)} images")
        self.ds = ds.filter(
            lambda row, ids_with_gt: row["id"] in ids_with_gt,
            fn_kwargs={"ids_with_gt": ids_with_gt},
            num_proc=min(8, os.cpu_count()),
        )

        # map img-id → list(category_id) for quick lookup in __getitem__
        self.imgid2labels = {
            img_id: [a["category_id"] for a in anns]
            for img_id, anns in coco.imgToAnns.items() if len(anns)
        }

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        row   = self.ds[idx]
        img   = row["image"].convert("RGB")
        img_id = row["id"]

        target = torch.zeros(80, dtype=torch.float32)
        for cid in self.imgid2labels[img_id]:
            target[COCO14_ID_TO_IDX[cid]] = 1.0

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)
        return img, target