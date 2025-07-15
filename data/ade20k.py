# ade20k_sceneparse150.py
import os, io, csv, functools, re, warnings, torch
from datasets import load_dataset
from torch.utils.data import Dataset
from PIL import Image
from typing import Dict, List, Sequence, Union, Tuple
from tqdm import tqdm

################################################################################
# 1.  Category mapping (id ↔ name ↔ aliases)
################################################################################

_SCENE150_CSV = (
    "https://raw.githubusercontent.com/CSAILVision/sceneparsing/master/objectInfo150.csv"
)

@functools.lru_cache(maxsize=None)
def _load_scene150_mapping() -> Tuple[List[str], Dict[str,int]]:
    """
    Returns
    -------
    idx2name : list length-150 with canonical class names
    alias2idx : dict mapping every alias (lc, stripped) → class-index
    """
    import requests  # local import keeps your dependencies optional
    text = requests.get(_SCENE150_CSV, timeout=10).text
    reader = csv.DictReader(io.StringIO(text))
    idx2name, alias2idx = [], {}

    for row in reader:
        idx = int(row["Idx"]) - 1             # 0-based
        aliases = [a.strip().lower() for a in row["Name"].split(";")]
        canonical = aliases[0]                # e.g. “wall”
        if len(idx2name) <= idx:
            idx2name.extend([""] * (idx + 1 - len(idx2name)))
        idx2name[idx] = canonical
        for alias in aliases:
            alias2idx[alias] = idx
    return idx2name, alias2idx


################################################################################
# 2.  ADE20K → multi-hot SceneParse150 dataset
################################################################################

class _ADE20K(Dataset):
    """
    HuggingFace ADE20K (1aurent/ADE20K) ➜ multi-label image-level dataset
    for the 150 SceneParse categories.

    Each sample = (image, 150-D float32 multi-hot tensor).
    """
    _HF_CACHE, _ALIAS = {}, None  # share across instances

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        target_transform=None,
    ):
        assert split in {"train", "validation"}, "ADE20K provides only these splits."
        self.transform, self.target_transform = transform, target_transform

        # ------------------------------------------------------------------ HF dataset
        if split not in self._HF_CACHE:
            self._HF_CACHE[split] = load_dataset(
                "1aurent/ADE20K",
                split=split,
                cache_dir=root,
                num_proc=min(8, os.cpu_count() or 2),
            )
        self.ds = self._HF_CACHE[split]

        # ------------------------------------------------------------------ mappings
        if _ADE20K._ALIAS is None:
            _, _ADE20K._ALIAS = _load_scene150_mapping()
        self.alias2idx = _ADE20K._ALIAS

        print(f"Using all {len(self.ds)} images (including those with zero labels)")

    # -------------------------------------------------------------- boilerplate
    def __len__(self): 
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
        img: Image.Image = row["image"].convert("RGB")

        target = torch.zeros(150, dtype=torch.float32)
        # "objects" is a list of dicts; each has a 'name' and possibly 'parts'
        for obj in row["objects"]:
            name = obj["name"].lower().strip() if isinstance(obj, dict) else str(obj).lower()
            for token in re.split(r"[;/]", name):
                idx = self.alias2idx.get(token.strip())
                if idx is not None:
                    target[idx] = 1.0

        if self.transform:          img   = self.transform(img)
        if self.target_transform:   target = self.target_transform(target)
        return img, target


################################################################################
# 3.  Convenience wrapper matching your BaseData pattern
################################################################################

from data.base import BaseData, BaseTransforms  

class ADE20K(BaseData):
    """Plug-and-play replacement for your DTD / COCO loaders."""

    def __init__(
        self,
        dataset_path: str,
        transforms: BaseTransforms = None,
        val_split: float = 0.0,
        seed: int = None,
    ):
        self.transforms = PlainTransforms() if transforms is None else transforms
        self.train_transform = self.transforms.train_transform
        self.eval_transform  = self.transforms.eval_transform
        super().__init__(dataset_path, val_split, seed)

    # ---------------------- meta
    @property
    def num_classes(self) -> int: 
        return 150

    # ---------------------- download (no explicit files – HF cache handles it)
    def download_datasets(self):
        # trigger download/cache only once
        _ADE20K(self.dataset_path, split="train")
        _ADE20K(self.dataset_path, split="validation")

    # ---------------------- splits
    @property
    def full_train_dataset(self):
        return _ADE20K(
            self.dataset_path, split="train", transform=self.train_transform
        )

    @property
    def full_train_dataset_eval_transforms(self):
        return _ADE20K(
            self.dataset_path, split="train", transform=self.eval_transform
        )

    @property
    def test_dataset(self):
        return _ADE20K(
            self.dataset_path, split="validation", transform=self.eval_transform
        )