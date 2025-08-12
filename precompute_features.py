import os
import hydra
from omegaconf import OmegaConf
from lightning import seed_everything
import torch

def _set_hf_env(cfg):
    # Use hard assignment, not setdefault
    os.environ["HF_HOME"] = cfg.paths.hf_cache_path
    os.environ["HF_DATASETS_CACHE"] = cfg.paths.hf_cache_path
    os.environ["HF_MODULES_CACHE"] = os.path.join(cfg.paths.hf_cache_path, "modules")
    os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(cfg.paths.hf_cache_path, "hub")
    os.environ["TRANSFORMERS_CACHE"] = cfg.paths.model_path

@hydra.main(version_base=None, config_path="configs", config_name="precompute.yaml")
def main(cfg):
    seed_everything(cfg.seed)
    _set_hf_env(cfg)   # set env first

    from builder import (
        build_backbone, build_audio_data, build_image_data,
        image_multiclass_datasets, image_multilabel_datasets,
        audio_multiclass_datasets, audio_multilabel_datasets
    )
    from data.utils import FeatureDataset

    print("HF_DATASETS_CACHE:", os.environ.get("HF_DATASETS_CACHE"))
    print("HUGGINGFACE_HUB_CACHE:", os.environ.get("HUGGINGFACE_HUB_CACHE"))

    # Decide absolute output dir (Hydra changes CWD)
    out_dir = hydra.utils.to_absolute_path(
        os.path.join(cfg.paths.data_path, "precache", cfg.dataset.name, cfg.backbone.name)
    )
    os.makedirs(out_dir, exist_ok=True)

    # Build backbone & data (ensure load_dataset uses the same cache)
    backbone = build_backbone(cfg)

    if cfg.dataset.name in image_multiclass_datasets or cfg.dataset.name in image_multilabel_datasets:
        data = build_image_data(cfg)
    elif cfg.dataset.name in audio_multiclass_datasets or cfg.dataset.name in audio_multilabel_datasets:
        data = build_audio_data(cfg)
    else:
        raise NotImplementedError(f"Dataset {cfg.dataset.name} not implemented")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def extract_and_save(split_name: str, split_ds):
        out_path = os.path.join(out_dir, f"{split_name}.pth")
        if os.path.exists(out_path):
            print(f"Skip {split_name}, exists:", out_path)
            return out_path

        fd = FeatureDataset(
            model=backbone,
            dataset=split_ds,
            cache=False,
            batch_size=256,
            num_workers=8,
            device=device,
            feature_map=cfg.dataset.feature_map,
            name=cfg.backbone.name,
            name_dataset=cfg.dataset.name,
            load_ram=getattr(cfg.dataset, "load_ram", True),
        )
        torch.save((fd.features, fd.labels), out_path)
        print("Saved:", out_path)
        return out_path

    train_path = extract_and_save("train", data.train_dataset)
    val_path = extract_and_save("valid", getattr(data, "valid_dataset", None)) if hasattr(data, "valid_dataset") else None
    test_path = extract_and_save("test", data.test_dataset)

    print("precache_path_train:", train_path)
    print("precache_path_test: ", test_path)
    print("precache_path_val:  ", val_path)

if __name__ == "__main__":
    main()