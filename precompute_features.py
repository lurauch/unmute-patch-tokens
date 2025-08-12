# precompute_features.py
import os
import sys
import copy
import torch
import hydra
from omegaconf import OmegaConf
from lightning import seed_everything

from builder import (
    build_backbone, build_audio_data, build_image_data,
    image_multiclass_datasets, image_multilabel_datasets,
    audio_multiclass_datasets, audio_multilabel_datasets
)
from data.utils import FeatureDataset

def is_image(name: str) -> bool:
    return name in image_multiclass_datasets or name in image_multilabel_datasets

def is_audio(name: str) -> bool:
    return name in audio_multiclass_datasets or name in audio_multilabel_datasets

@hydra.main(version_base=None, config_path="configs", config_name="precompute.yaml")
def main(cfg):
    seed_everything(cfg.seed)

    # Route HF caches to cluster paths (derived from cfg)
    os.environ.setdefault("HF_HOME", cfg.paths.hf_cache_path)
    os.environ.setdefault("HF_DATASETS_CACHE", cfg.paths.hf_cache_path)
    os.environ.setdefault("HF_MODULES_CACHE", os.path.join(cfg.paths.hf_cache_path, "modules"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(cfg.paths.hf_cache_path, "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", cfg.paths.model_path)

    # Decide output dir
    out_dir = os.path.join(cfg.paths.data_path, "precache", cfg.dataset.name, cfg.backbone.name)
    os.makedirs(out_dir, exist_ok=True)

    # Build backbone
    backbone = build_backbone(cfg)

    if is_image(cfg.dataset.name):
        data = build_image_data(cfg)
    elif is_audio(cfg.dataset.name):
        data = build_audio_data(cfg)
    else:
        raise NotImplementedError(f"Dataset {cfg.dataset.name} not implemented")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Helper to compute and save one split
    def extract_and_save(split_name: str, split_ds):

        fname = f"{split_name}.pth"
        out_path = os.path.join(out_dir, fname)
        if os.path.exists(out_path):
            print(f"Features for {split_name} already exist at {out_path}, skipping.")
            return out_path
        
        print(f"Extracting features for {split_name}")
        fd = FeatureDataset(
            model=backbone,
            dataset=split_ds,
            cache=False,                 # we save explicitly below
            batch_size=256,
            num_workers=8,
            device=device,
            feature_map=cfg.dataset.feature_map,
            name=cfg.backbone.name,
            name_dataset=cfg.dataset.name,
            load_ram=getattr(cfg.dataset, "load_ram", True),
        )

        torch.save((fd.features, fd.labels), out_path)
        print(f"Saved features: {out_path}")
        return out_path

    train_path = extract_and_save("train", data.train_dataset)
    
    try:
        val_path = extract_and_save("valid", data.valid_dataset)
    except:
        print("No valid dataset found")
        val_path = None

    test_path = extract_and_save("test", data.test_dataset)

    print(f"precache_path_train: {train_path}")
    print(f"precache_path_test:  {test_path}")
    print(f"precache_path_val:   {val_path}")

if __name__ == "__main__":
    main()