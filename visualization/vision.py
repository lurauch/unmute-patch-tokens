#%%
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import soundfile as sf
import librosa
import librosa.display
from pathlib import Path
from scipy.ndimage import zoom
import random
import sys
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import your existing builders and transforms
from builder import build_backbone, build_image_data
from omegaconf import OmegaConf


backbone_config = "dinov2_small"
dataset_config = "tiny_imagenet"


def load_configs(backbone_config, dataset_config):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    configs_dir = os.path.join(project_root, "configs")
    
    # Load backbone config
    backbone_config_path = os.path.join(configs_dir, "backbone", f"{backbone_config}.yaml")
    with open(backbone_config_path, 'r') as f:
        backbone_config = yaml.safe_load(f)
    
    # Load dataset config
    dataset_config_path = os.path.join(configs_dir, "dataset", f"{dataset_config}.yaml")
    with open(dataset_config_path, 'r') as f:
        dataset_config = yaml.safe_load(f)
    
    # Create the combined config structure
    config = {
        'backbone': backbone_config,
        'dataset': dataset_config
    }
    
    # Convert to OmegaConf for compatibility with your builder
    cfg = OmegaConf.create(config)
    
    print(f"Loaded configuration from:")
    print(f"  Backbone: {backbone_config_path}")
    print(f"  Dataset: {dataset_config_path}")
    
    return cfg


cfg = load_configs(backbone_config, dataset_config)


model = build_backbone(cfg)
model.eval()


data = build_image_data(cfg)


#%%

model

#%%

data.train_dataset[0]
#%%
import math, random, torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.transforms.functional import normalize

# ---------- 0. dataset meta-data --------------------------------
DATASET_META = {
    "voc2007": {
        "classes": [
            "aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair","cow",
            "diningtable","dog","horse","motorbike","person","pottedplant","sheep","sofa",
            "train","tvmonitor"
        ],
        "multi_label": True,
    },
    "cifar10": {
        "classes": [
            "airplane","automobile","bird","cat","deer",
            "dog","frog","horse","ship","truck"
        ],
        "multi_label": False,
    },
    "tiny_imagenet": {        # numeric labels only
        "classes": None,
        "multi_label": False,
    },
}

ds_name   = dataset_config.lower()
assert ds_name in DATASET_META, f"Unknown dataset: {ds_name}"
CLS_NAMES = DATASET_META[ds_name]["classes"]
IS_MULTI  = DATASET_META[ds_name]["multi_label"]

# ---------- helpers ---------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def unnorm(t):
    return normalize(
        t,
        mean=[-m/s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
        std=[1/s for s in IMAGENET_STD]
    )

def show_pair(img_t, attn_map, title, alpha=0.6):
    """Display original image and attention overlay next to each other."""
    img_vis = unnorm(img_t).clamp(0, 1).cpu().permute(1, 2, 0)  # H×W×3
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    # left: plain image
    axs[0].imshow(img_vis);  axs[0].set_title("Image");  axs[0].axis("off")
    # right: overlay
    axs[1].imshow(img_vis)
    axs[1].imshow(attn_map, cmap="jet", alpha=alpha)
    axs[1].set_title(title); axs[1].axis("off")
    plt.tight_layout(); plt.show()

# ---------- 1. sample image & label -----------------------------
idx, (img, y) = random.randrange(len(data.test_dataset)), data.test_dataset[random.randrange(len(data.test_dataset))]

# 1a. up-sample if needed (CIFAR-10 32 px, Tiny-IN 64 px) --------
if max(img.shape[1:]) < 224:
    img = F.interpolate(img.unsqueeze(0), size=(224, 224),
                        mode="bicubic", antialias=True)[0]

# 1b. label → text ------------------------------------------------
if IS_MULTI:                               # VOC multi-hot → names
    names = [c for c, f in zip(CLS_NAMES, y) if f > 0]
    label_text = "Classes: " + (", ".join(names) if names else "∅")
else:                                      # single label
    if torch.is_tensor(y) and y.ndim > 0:  # one-hot
        y = y.argmax().item()
    y_idx = int(y)
    label_text = (f"Class: {CLS_NAMES[y_idx]}"
                  if CLS_NAMES is not None
                  else f"Label: {y_idx}")   # Tiny-ImageNet

print(f"Image {idx} | {label_text}")

img_b = img.unsqueeze(0).to(next(model.parameters()).device)

# ---------- 2. forward-hook to capture last-layer attention -----
attn_buf = {}
def grab_attn(m, inp, out):
    x = inp[0]                                   # B×T×C
    B, T, C = x.shape
    qkv = m.qkv(x); q, k, _ = qkv.chunk(3, -1)
    H = m.num_heads; D = C // H
    q = q.reshape(B, T, H, D).permute(0,2,1,3)
    k = k.reshape(B, T, H, D).permute(0,2,1,3)
    scale = getattr(m, "scaling", 1 / math.sqrt(D))
    attn_buf["map"] = (q @ k.transpose(-2,-1) * scale).softmax(-1).detach()

hook = model.blocks[-1].attn.register_forward_hook(grab_attn)
_    = model(img_b)
hook.remove()

A        = attn_buf["map"][0]                    # heads × T × T
cls_map  = A[:, 0, 1:].mean(0)                   # (T-1,)

# ---------- 3. heat-map -----------------------------------------
g     = int(cls_map.numel() ** 0.5)
heat  = F.interpolate(cls_map.reshape(1, 1, g, g),
                      size=img.shape[1:], mode="bilinear",
                      
                      align_corners=False)[0, 0]
heat  = (heat - heat.min()) / (heat.max() - heat.min() + 1e-6)
UPSCALE = 512         # or 1024 if you need a full-page figure
if max(img.shape[1:]) < UPSCALE:
    img  = F.interpolate(img.unsqueeze(0),  size=(UPSCALE, UPSCALE),
                         mode="bicubic", antialias=True)[0]
    heat = F.interpolate(heat.unsqueeze(0).unsqueeze(0),
                         size=(UPSCALE, UPSCALE),
                         mode="bilinear", align_corners=False)[0, 0]
# ---------- 4. visualise ----------------------------------------
show_pair(img, heat.cpu().numpy(), label_text)