from enum import Enum
import torchvision
import torch
from data.base import BaseTransforms, BaseData
from torch.utils.data import Dataset


VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",    
]

class _MultiLabelVOC(Dataset):
    """Wrapper that converts VOCDetection targets → 20-dim one-hot vector."""

    def __init__(self, root: str, split: str, transform=None, year: str = "2007",
                 include_difficult: bool = True):
        self.base = torchvision.datasets.VOCDetection(
            root, year=year, image_set=split, download=False
        )
        self.transform = transform
        self.class_to_idx = {cls: i for i, cls in enumerate(VOC_CLASSES)}
        self.include_difficult = include_difficult

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, target = self.base[idx]                          # PIL, dict
        if self.transform is not None:
            img = self.transform(img)

        # always treat target["annotation"]["object"] as a list
        objs = target["annotation"]["object"]
        if not isinstance(objs, list):
            objs = [objs]

        y = torch.zeros(len(VOC_CLASSES), dtype=torch.float32)  # multi-hot
        for obj in objs:
            if not self.include_difficult and int(obj.get("difficult", "0")) == 1:
                continue
            cls_name = obj["name"]
            y[self.class_to_idx[cls_name]] = 1.0
        return img, y

class VOC2007(BaseData):

    def __init__(self,
                 dataset_path: str,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None) -> None:
        self.transforms = PlainTransforms() if transforms is None else transforms
        self.train_transform = self.transforms.train_transform
        self.eval_transform = self.transforms.eval_transform
        super().__init__(dataset_path, val_split, seed)

    @property
    def num_classes(self):
        return 20

    def download_datasets(self):    
        torchvision.datasets.VOCDetection(self.dataset_path, image_set="train", download=True, year="2007")
        torchvision.datasets.VOCDetection(self.dataset_path, image_set="test", download=True, year="2007")

    @property
    def full_train_dataset(self):
        return _MultiLabelVOC(
            self.dataset_path, split="train",
            transform=self.train_transform, year="2007"
        )

    @property
    def full_train_dataset_eval_transforms(self):
        return _MultiLabelVOC(
            self.dataset_path, split="train",
            transform=self.eval_transform, year="2007"
        )

    @property
    def test_dataset(self):
        return _MultiLabelVOC(
            self.dataset_path, split="test",
            transform=self.eval_transform, year="2007"
        )
