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
import timm.layers          # ➊ make sure this is executed **before** the model is built
timm.layers.set_fused_attn(False)
# Add the parent directory to the path so we can import from the root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import your existing builders and transforms
from builder import build_backbone, build_audio_data
from data.utils import EATTransforms
from omegaconf import OmegaConf


backbone_config = "eat_base"
dataset_config = "urban_sed"
paths_config = "workstation"
num_samples = 1 


def load_configs(backbone_config, dataset_config, paths_config):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    configs_dir = os.path.join(project_root, "configs")
    
    # Load backbone config
    backbone_config_path = os.path.join(configs_dir, "backbone", f"audio/{backbone_config}.yaml")
    with open(backbone_config_path, 'r') as f:
        backbone_config = yaml.safe_load(f)
    
    # Load dataset config
    dataset_config_path = os.path.join(configs_dir, "dataset", f"audio/{dataset_config}.yaml")
    with open(dataset_config_path, 'r') as f:
        dataset_config = yaml.safe_load(f)
    
    # Load paths config
    paths_config_path = os.path.join(configs_dir, "paths", f"{paths_config}.yaml")
    with open(paths_config_path, 'r') as f:
        paths_config = yaml.safe_load(f)
    
    # Create the combined config structure
    config = {
        'backbone': backbone_config,
        'dataset': dataset_config,
        'paths': paths_config
    }
    
    # Convert to OmegaConf for compatibility with your builder
    cfg = OmegaConf.create(config)
    
    print(f"Loaded configuration from:")
    print(f"  Backbone: {backbone_config_path}")
    print(f"  Dataset: {dataset_config_path}")
    
    return cfg


cfg = load_configs(backbone_config, dataset_config, paths_config)
model = build_backbone(cfg)
model.eval()
data = build_audio_data(cfg)
#%%
# Get the spectrogram data
index = 100
spec, label = data.test_dataset[index]
print(f"Spectrogram shape: {spec.shape}")  # Should be torch.Size([1, 1024, 128])

# Convert to numpy and remove batch dimension for plotting
spec_numpy = spec.squeeze(0).cpu().numpy()  # Shape becomes (1024, 128)

# Plot the spectrogram
plt.figure(figsize=(12, 6))
librosa.display.specshow(spec_numpy.T, cmap='viridis', sr=1, hop_length=1, 
                        x_axis='time', y_axis='mel')
plt.colorbar(format='%+2.0f dB')
plt.title(f'Spectrogram - Shape: {spec.shape}')
plt.tight_layout()
plt.show()

#%%
from datasets import load_dataset, Audio
import tempfile
import os
import soundfile as sf

dataset = load_dataset("lrauch/urban-sed", cache_dir="/home/datasets/hf_cache/urban-sed")
dataset = dataset.cast_column("audio", Audio(sampling_rate=16_000, decode=True))

#%%
# Access the audio data
sample = dataset["test"][index]
print(sample["label_names"])
audio_data = sample["audio"]["array"]
sr = sample["audio"]["sampling_rate"]

# Save audio file to same folder as script
# script_dir = os.path.dirname(os.path.abspath(__file__))
# temp_audio_path = os.path.join(script_dir, "audio_sample.wav")
# sf.write(temp_audio_path, audio_data, sr)
# print(f"Audio saved to: {temp_audio_path}")

# Play audio in IPython
import IPython.display as ipd
ipd.Audio(audio_data, rate=sr)


#%%


#%%
import math, random, torch, numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import librosa.display

device = next(model.parameters()).device
PATCH  = model.model.local_encoder.proj.kernel_size[0]      # e.g., 16
NORM_M, NORM_S = -4.268, 4.569

# ------------------ pick ONE random test sample ------------------
#idx = random.randrange(len(data.test_dataset))
idx = index
spec, label = data.test_dataset[idx]              # spec: (1, T, F), already normalized for the model
spec_b = spec.unsqueeze(0).to(device)             # [1,1,T,F]
print("LABEL:", label)

# ------------------ LAST-BLOCK CLS → PATCH attention ------------------
attn_buf = {}
def hook_attn(m, inp, out):
    # inp[0]: tokens [B, Tok, C]
    x = inp[0]
    B, Tok, C = x.shape
    q, k, _ = m.qkv(x).chunk(3, -1)
    H = m.num_heads; D = C // H
    q = q.reshape(B, Tok, H, D).permute(0, 2, 1, 3)          # [B,H,Tok,D]
    k = k.reshape(B, Tok, H, D).permute(0, 2, 1, 3)          # [B,H,Tok,D]
    scale = getattr(m, "scaling", 1 / math.sqrt(D))
    attn_buf["A"] = (q @ k.transpose(-2, -1) * scale).softmax(-1).detach()   # [B,H,Tok,Tok]

h_attn = model.model.blocks[-1].attn.register_forward_hook(hook_attn)
with torch.no_grad():
    _ = model(spec_b)
h_attn.remove()

A = attn_buf["A"][0]                     # [H, Tok, Tok]
cls_map = A[:, 0, 1:].mean(0)            # [Tok-1] heads-avg, CLS row, drop CLS->CLS

# ------------------ PATCH GRID + PAD MASK (reuse your logic) ------------------
def detect_n_frames_from_spec(spec, norm_mean=-4.268, norm_std=4.569, eps=1e-6):
    # spec: [1, T, F] normalized
    pad_val = (-norm_mean) / (norm_std * 2)
    row_is_pad = (spec.squeeze(0) - pad_val).abs().max(dim=-1).values < eps  # [T]
    return int((~row_is_pad).sum().item())

T, F_ = spec.shape[1:]
proj = model.model.local_encoder.proj
k_t, k_f = proj.kernel_size
s_t, s_f = proj.stride
p_t, p_f = getattr(proj, "padding", (0, 0))
d_t, d_f = getattr(proj, "dilation", (1, 1))

H_ps = (T + 2*p_t - d_t*(k_t - 1) - 1) // s_t + 1
W_ps = (F_ + 2*p_f - d_f*(k_f - 1) - 1) // s_f + 1

cls_to_patches = cls_map                        # [H_ps*W_ps]

n_frames = detect_n_frames_from_spec(spec, NORM_M, NORM_S)
starts_t = torch.arange(0, T - k_t + 1, s_t, device=cls_to_patches.device)  # len H_ps
valid_time = (starts_t + k_t) <= n_frames
patch_mask = valid_time[:, None].expand(H_ps, W_ps).reshape(-1)             # [H_ps*W_ps]

if cls_to_patches.numel() != H_ps * W_ps:
    print(f"Token mismatch: got {cls_to_patches.numel()}, expected {H_ps*W_ps}")
print(f"T={T}, F={F_}, k_t={k_t}, s_t={s_t}, n_frames={n_frames}, "
      f"H_ps={H_ps}, W_ps={W_ps}, valid_patches={int(patch_mask.sum())}/{H_ps*W_ps}")

# mask + renorm (CLS map)
att_cls = cls_to_patches.clone()
att_cls[~patch_mask] = 0
s = att_cls.sum()
if s > 0:
    att_cls = att_cls / s
heat_cls = att_cls.reshape(H_ps, W_ps)  # [H_ps, W_ps]

# ------------------ PENULTIMATE FEATURES (‖h‖₂ and cos to CLS) ------------------
penult_buf = {}
def hook_penult(m, inp, out):
    # out is tokens [B, Tok, D] for timm-style ViTs; handle tuples defensively
    y = out[0] if isinstance(out, (tuple, list)) else out
    penult_buf["H"] = y.detach()         # [B, Tok, D]

h_pen = model.model.blocks[-2].register_forward_hook(hook_penult)
with torch.no_grad():
    _ = model(spec_b)
h_pen.remove()

H_tok = penult_buf["H"][0]               # [Tok, D]
h_cls = H_tok[0:1]                       # [1, D]
h_p   = H_tok[1:]                        # [H_ps*W_ps, D]

# (a) energy map
energy = torch.norm(h_p, dim=-1)         # [H_ps*W_ps]
energy[~patch_mask] = 0
if energy.max() > 0:
    energy = (energy - energy.min()) / (energy.max() - energy.min() + 1e-6)
heat_energy = energy.reshape(H_ps, W_ps)

# (b) cosine to CLS
h_cls_n = F.normalize(h_cls, dim=-1)     # [1, D]
h_p_n   = F.normalize(h_p,   dim=-1)     # [H_ps*W_ps, D]
cos = (h_p_n @ h_cls_n.T).squeeze(-1)    # [H_ps*W_ps]
cos[~patch_mask] = 0
if cos.max() > 0:
    cos = (cos - cos.min()) / (cos.max() - cos.min() + 1e-6)
heat_cos = cos.reshape(H_ps, W_ps)

# ------------------ UPSAMPLE heatmaps to spectrogram size ------------------
def up2spec(h):
    z = F.interpolate(h[None, None], size=(T, F_), mode='bilinear', align_corners=False)[0, 0]
    z = (z - z.min()) / (z.max() - z.min() + 1e-6)
    return z.cpu().numpy()

heat_cls_up    = up2spec(heat_cls)
heat_energy_up = up2spec(heat_energy)
heat_cos_up    = up2spec(heat_cos)

# ------------------ de-normalize spec for display ------------------
mel_denorm = spec.squeeze(0).cpu().numpy() * (NORM_S*2) + NORM_M
mel_power  = np.power(10.0, mel_denorm / 10.0)
mel_db     = librosa.power_to_db(mel_power, ref=np.max)

# ------------------ PLOT: spectrogram + 3 maps + two overlays ------------------


cmap_heat = 'turbo'

fig, axs = plt.subplots(2, 3, figsize=(16, 9))

# (0,0): spectrogram
librosa.display.specshow(mel_db.T, cmap='viridis', ax=axs[0,0], sr=1, hop_length=1)
axs[0,0].axis('off'); axs[0,0].set_title("Spectrogram")

# (0,1): CLS attention
axs[0,1].imshow(heat_cls_up.T, cmap=cmap_heat, vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
axs[0,1].set_title("CLS→patch (last block)"); axs[0,1].axis('off')

# (0,2): penult energy
axs[0,2].imshow(heat_energy_up.T, cmap=cmap_heat, vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
axs[0,2].set_title("Penultimate energy ‖h‖₂"); axs[0,2].axis('off')

# (1,0): overlay CLS
librosa.display.specshow(mel_db.T, cmap='viridis', ax=axs[1,0], sr=1, hop_length=1)
axs[1,0].axis('off')
axs[1,0].imshow(np.power(heat_cls_up, 0.6).T, cmap=cmap_heat, vmin=0.0, vmax=1.0,
                alpha=0.30, origin='lower', aspect='auto', zorder=2)
axs[1,0].contour(np.power(heat_cls_up, 0.6).T, levels=[0.6, 0.8, 0.9],
                 colors='w', linewidths=0.6, alpha=0.7, origin='lower')
axs[1,0].set_title("Overlay: CLS attention")

# (1,1): penult cosine to CLS
axs[1,1].imshow(heat_cos_up.T, cmap=cmap_heat, vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
axs[1,1].set_title("Penultimate cos(h, CLS)"); axs[1,1].axis('off')

# (1,2): overlay penult cosine
librosa.display.specshow(mel_db.T, cmap='viridis', ax=axs[1,2], sr=1, hop_length=1)
axs[1,2].axis('off')
axs[1,2].imshow(np.power(heat_cos_up, 0.6).T, cmap=cmap_heat, vmin=0.0, vmax=1.0,
                alpha=0.30, origin='lower', aspect='auto', zorder=2)
axs[1,2].contour(np.power(heat_cos_up, 0.6).T, levels=[0.6, 0.8, 0.9],
                 colors='w', linewidths=0.6, alpha=0.7, origin='lower')
axs[1,2].set_title("Overlay: penult cos(h, CLS)")

plt.tight_layout(); plt.show()

#%%

import math, random, torch, numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import librosa.display

device = next(model.parameters()).device
PATCH  = model.model.local_encoder.proj.kernel_size[0]      # 16
NORM_M, NORM_S = -4.268, 4.569

idx      = random.randrange(len(data.test_dataset))
spec, label  = data.test_dataset[idx]                    # (1, T, F)
spec_b   = spec.unsqueeze(0).to(device)
print("LABEL:", label)

# ---------- grab CLS→patch attention ----------------------------
attn_buf = {}
def hook(m, inp, out):
    x = inp[0]
    B, Tok, C = x.shape
    q, k, _ = m.qkv(x).chunk(3, -1)
    H = m.num_heads; D = C // H
    q = q.reshape(B, Tok, H, D).permute(0,2,1,3)
    k = k.reshape(B, Tok, H, D).permute(0,2,1,3)
    scale = getattr(m, "scaling", 1 / math.sqrt(D))
    attn_buf["A"] = (q @ k.transpose(-2,-1) * scale).softmax(-1).detach()

h = model.model.blocks[-1].attn.register_forward_hook(hook)
_ = model(spec_b);  h.remove()

A        = attn_buf["A"][0]             # heads × Tok × Tok
cls_map  = A[:, 0, 1:].mean(0)          # (Tok-1,)

# ---------- build patch grid using conv params + mask padded tokens ----------
import torch

def detect_n_frames_from_spec(spec, norm_mean=-4.268, norm_std=4.569, eps=1e-6):
    # spec: [1, T, F] already normalized
    pad_val = (-norm_mean) / (norm_std * 2)  # value that zero-padded frames become after normalization
    row_is_pad = (spec.squeeze(0) - pad_val).abs().max(dim=-1).values < eps  # [T]
    # count non-pad from start (padding was appended at the end)
    return int((~row_is_pad).sum().item())

T, F_ = spec.shape[1:]
proj = model.model.local_encoder.proj
k_t, k_f = proj.kernel_size
s_t, s_f = proj.stride
p_t, p_f = getattr(proj, "padding", (0, 0))
d_t, d_f = getattr(proj, "dilation", (1, 1))

H_ps = (T + 2*p_t - d_t*(k_t - 1) - 1) // s_t + 1
W_ps = (F_ + 2*p_f - d_f*(k_f - 1) - 1) // s_f + 1

# CLS→patch attention you computed above
cls_to_patches = cls_map  # [H_ps*W_ps]

# Build a mask: a patch is valid iff its full window lies within non-padded frames
n_frames = detect_n_frames_from_spec(spec, NORM_M, NORM_S)
starts_t = torch.arange(0, T - k_t + 1, s_t, device=cls_to_patches.device)  # len H_ps
valid_time = (starts_t + k_t) <= n_frames  # STRICT: window end must be <= n_frames
patch_mask = valid_time[:, None].expand(H_ps, W_ps).reshape(-1)  # [H_ps*W_ps]

# Sanity checks
if cls_to_patches.numel() != H_ps * W_ps:
    print(f"Token mismatch: got {cls_to_patches.numel()}, expected {H_ps*W_ps}")
print(f"T={T}, F={F_}, k_t={k_t}, s_t={s_t}, n_frames={n_frames}, "
      f"H_ps={H_ps}, W_ps={W_ps}, valid_patches={int(patch_mask.sum())}/{H_ps*W_ps}")

# Mask and renormalize
att = cls_to_patches.clone()
att[~patch_mask] = 0
s = att.sum()
if s > 0:
    att = att / s

# Reshape and upsample
heat = att.reshape(H_ps, W_ps)
heat_up = F.interpolate(heat[None, None], size=(T, F_), mode='bilinear', align_corners=False)[0, 0]
heat_up = (heat_up - heat_up.min()) / (heat_up.max() - heat_up.min() + 1e-6)

# ---------- de-normalise spec for display ----------
mel_denorm = spec.squeeze(0).cpu().numpy() * (NORM_S*2) + NORM_M
mel_power  = np.power(10.0, mel_denorm / 10.0)
mel_db     = librosa.power_to_db(mel_power, ref=np.max)

# ---------- plot ----------
cmap_heat = 'turbo'  # try: 'viridis', 'cividis', 'plasma', 'inferno'

fig, axs = plt.subplots(2, 2, figsize=(12, 7))

librosa.display.specshow(mel_db.T, cmap='viridis', ax=axs[0,0], sr=1, hop_length=1)
axs[0,0].axis('off'); axs[0,0].set_title("Spectrogram")

axs[0,1].imshow(heat_up.T, cmap=cmap_heat, vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
axs[0,1].set_title("Heat map (masked)"); axs[0,1].axis('off')

librosa.display.specshow(mel_db.T, cmap='viridis', ax=axs[1,0], sr=1, hop_length=1)
axs[1,0].axis('off')

# Soften heat intensities (gamma) and lower opacity
heat_disp = np.power(heat_up, 0.6)  # 0.5–0.8 works well

axs[1,0].imshow(
    heat_disp.T, cmap=cmap_heat, vmin=0.0, vmax=1.0,
    alpha=0.30, origin='lower', aspect='auto', zorder=2
)

# Optional: thin contours to highlight peaks without obscuring spectrogram
axs[1,0].contour(
    heat_disp.T, levels=[0.6, 0.75, 0.9],
    colors='w', linewidths=0.6, alpha=0.7, origin='lower'
)

axs[1,0].set_title("Overlay (spectrogram emphasized)")

axs[1,1].imshow(heat_up.T, cmap=cmap_heat, vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
axs[1,1].set_title("Heat map: freq×time"); axs[1,1].axis('off')

plt.tight_layout(); plt.show()
