#%%%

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
num_samples = 1 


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


data = build_audio_data(cfg)

#%%

model

#%%

data.train_dataset[189][0].shape


#%%

import math, random, torch, numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import librosa.display

device = next(model.parameters()).device
PATCH  = model.model.local_encoder.proj.kernel_size[0]      # 16
NORM_M, NORM_S = -4.268, 4.569

idx      = random.randrange(len(data.test_dataset))
spec, _  = data.test_dataset[idx]                    # (1, T, F)
spec_b   = spec.unsqueeze(0).to(device)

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







#%%
v
data.train_dataset[189][0].shape
#%%
import torch.nn.functional as F

class EATAttentionExtractorCorrected:
    def __init__(self, model):
        self.model = model
        self.attention_maps = None
        self.hook_handle = None
        self._setup_hook()
    
    def _setup_hook(self):
        """Setup hook to capture attention weights from the last transformer block"""
        last_attn = self.model.model.blocks[-1].attn
        
        def attention_hook(module, input, output):
            x = input[0]                                     # (B, N, C)
            B, N, C = x.shape
            qkv = module.qkv(x).reshape(
                B, N, 3, module.num_heads, C // module.num_heads
            ).permute(2, 0, 3, 1, 4)
            q, k, _ = qkv

            scale = (C // module.num_heads) ** -0.5
            attn = (q @ k.transpose(-2, -1)) * scale

            # --- ADD THE MISSING PIECE ------------------------------------------
            if hasattr(module, "rel_pos_bias"):
                attn = attn + module.rel_pos_bias()          # timm ≥0.9
            elif hasattr(module, "relative_position_bias_table"):
                rel_pos = module.relative_position_bias_table[
                    module.relative_position_index.view(-1)
                ].view(N, N, -1).permute(2, 0, 1).unsqueeze(0)
                attn = attn + rel_pos
            # --------------------------------------------------------------------

            attn = attn.softmax(dim=-1)
            self.attention_maps = attn.detach()
        
        self.hook_handle = last_attn.register_forward_hook(attention_hook)
        print(f"Attention hook registered on block {len(self.model.model.blocks)-1}")
    
    def get_patch_info(self, audio_tensor):
        """Get patch information matching the EAT implementation"""
        if audio_tensor.dim() == 3:
            input_tensor = audio_tensor.unsqueeze(0)
        else:
            input_tensor = audio_tensor
            
        B, _, T, F = input_tensor.shape  # Following the EAT code exactly
        ps = self.model.model.local_encoder.proj.kernel_size[0]
        H_ps, W_ps = T // ps, F // ps  # This is how EAT calculates it
        
        print(f"Input shape: {input_tensor.shape}")
        print(f"T={T}, F={F}, patch_size={ps}")
        print(f"H_ps={H_ps}, W_ps={W_ps} (following EAT calculation)")
        
        return H_ps, W_ps, ps
    
    def visualize_corrected_attention(self, audio_tensor, head_idx=0, save_path=None):
        """
        Visualize attention using the same patch ordering as EAT feature extraction
        """
        # Get patch info the same way as EAT
        H_ps, W_ps, ps = self.get_patch_info(audio_tensor)
        
        # Extract attention maps
        attention_maps = self.extract_attention(audio_tensor)
        print(f"Attention maps shape: {attention_maps.shape}")
        
        # Get the original spectrogram
        if audio_tensor.dim() == 3:
            spec = audio_tensor[0]  # [1024, 128]
        else:
            spec = audio_tensor[0, 0]
        
        # Extract attention for the specified head
        attn_head = attention_maps[0, head_idx]  # [seq_len, seq_len]
        cls_attention = attn_head[0, 1:]  # [n_patches,] - CLS attention to patches
        
        print(f"CLS attention shape: {cls_attention.shape}")
        print(f"Expected: {H_ps * W_ps} patches")
        
        # CORRECTED: Reshape according to EAT's patch ordering
        # EAT uses: H_ps, W_ps = T // ps, F // ps
        # So we reshape as (H_ps, W_ps) = (time_patches, freq_patches)
        cls_attention_2d = cls_attention.reshape(H_ps, W_ps)  # [64, 8]
        
        print(f"Reshaped attention: {cls_attention_2d.shape}")
        print(f"This should be: (time_patches={H_ps}, freq_patches={W_ps})")
        
        # Debug: Check which dimension has high attention
        time_attention = cls_attention_2d.mean(dim=1)  # Average over freq patches
        freq_attention = cls_attention_2d.mean(dim=0)  # Average over time patches
        
        print(f"\nAttention analysis:")
        print(f"Time attention range: {time_attention.min():.6f} to {time_attention.max():.6f}")
        print(f"Freq attention range: {freq_attention.min():.6f} to {freq_attention.max():.6f}")
        
        # Check if attention is concentrated at the end of time (padding region)
        print(f"First 10 time patches attention: {time_attention[:10].mean():.6f}")
        print(f"Last 10 time patches attention: {time_attention[-10:].mean():.6f}")
        
        # Check if attention is concentrated at high frequencies
        print(f"Low freq patches (0-3) attention: {freq_attention[:4].mean():.6f}")
        print(f"High freq patches (4-7) attention: {freq_attention[4:].mean():.6f}")
        
        # Upsample to spectrogram resolution
        cls_attention_upsampled = F.interpolate(
            cls_attention_2d.unsqueeze(0).unsqueeze(0),
            size=(spec.shape[0], spec.shape[1]),
            mode='bilinear',
            align_corners=False
        ).squeeze()
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        
        # Row 1: Input analysis
        axes[0, 0].imshow(spec.T, aspect='auto', origin='lower', cmap='viridis')
        axes[0, 0].set_title('Original Spectrogram')
        axes[0, 0].set_xlabel('Time Frames')
        axes[0, 0].set_ylabel('Mel Bins')
        
        # Show the actual padding region
        axes[0, 1].imshow(spec.T, aspect='auto', origin='lower', cmap='viridis')
        # Highlight potential padding region (if audio is shorter than 1024 frames)
        # The EAT transform pads at the END of time dimension
        axes[0, 1].axvline(x=spec.shape[0]-100, color='red', linewidth=2, label='Potential padding start')
        axes[0, 1].set_title('Spectrogram (red line = potential padding)')
        axes[0, 1].set_xlabel('Time Frames')
        axes[0, 1].set_ylabel('Mel Bins')
        axes[0, 1].legend()
        
        # Attention at patch resolution
        im1 = axes[0, 2].imshow(cls_attention_2d.T, aspect='auto', origin='lower', cmap='hot')
        axes[0, 2].set_title(f'Attention (Head {head_idx}) - Patch Resolution')
        axes[0, 2].set_xlabel('Time Patches (0=start, 63=end)')
        axes[0, 2].set_ylabel('Freq Patches (0=low, 7=high)')
        plt.colorbar(im1, ax=axes[0, 2])
        
        # Attention distribution plots
        axes[0, 3].plot(time_attention.cpu().numpy(), 'b-', label='Time attention')
        axes[0, 3].set_title('Attention vs Time Patches')
        axes[0, 3].set_xlabel('Time Patch Index')
        axes[0, 3].set_ylabel('Mean Attention')
        axes[0, 3].axvline(x=50, color='red', alpha=0.5, label='Late time patches')
        axes[0, 3].legend()
        
        # Row 2: Upsampled and overlays
        im2 = axes[1, 0].imshow(cls_attention_upsampled.T, aspect='auto', origin='lower', cmap='hot')
        axes[1, 0].set_title(f'Upsampled Attention Map')
        axes[1, 0].set_xlabel('Time Frames')
        axes[1, 0].set_ylabel('Mel Bins')
        plt.colorbar(im2, ax=axes[1, 0])
        
        # Overlay
        spec_norm = (spec - spec.min()) / (spec.max() - spec.min())
        overlay = plt.cm.hot(cls_attention_upsampled.cpu().numpy())
        overlay[..., 3] = cls_attention_upsampled.cpu().numpy() * 0.7
        
        axes[1, 1].imshow(spec_norm.T, aspect='auto', origin='lower', cmap='viridis', alpha=0.7)
        axes[1, 1].imshow(overlay.transpose(1, 0, 2), aspect='auto', origin='lower')
        axes[1, 1].set_title('Spectrogram + Attention Overlay')
        axes[1, 1].set_xlabel('Time Frames')
        axes[1, 1].set_ylabel('Mel Bins')
        
        # Frequency attention plot
        axes[1, 2].plot(freq_attention.cpu().numpy(), 'g-', label='Freq attention')
        axes[1, 2].set_title('Attention vs Frequency Patches')
        axes[1, 2].set_xlabel('Freq Patch Index (0=low, 7=high)')
        axes[1, 2].set_ylabel('Mean Attention')
        axes[1, 2].legend()
        
        # Show actual spectrogram statistics
        time_chunks = torch.chunk(spec, 8, dim=0)  # Split into 8 time segments
        time_means = [chunk.mean().item() for chunk in time_chunks]
        axes[1, 3].plot(time_means, 'r-', label='Spectrogram energy')
        axes[1, 3].set_title('Spectrogram Energy vs Time')
        axes[1, 3].set_xlabel('Time Segment')
        axes[1, 3].set_ylabel('Mean Energy')
        axes[1, 3].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Corrected visualization saved to {save_path}")
        
        plt.show()
        
        return cls_attention_upsampled, cls_attention_2d
    
    def extract_attention(self, audio_tensor):
        """Extract attention maps for audio input"""
        if audio_tensor.dim() == 3:
            input_tensor = audio_tensor.unsqueeze(0)
        else:
            input_tensor = audio_tensor
        
        self.attention_maps = None
        with torch.no_grad():
            _ = self.model(input_tensor)
        
        if self.attention_maps is None:
            raise RuntimeError("Failed to extract attention maps")
        
        return self.attention_maps
    
    def cleanup(self):
        """Remove the hook"""
        if self.hook_handle:
            self.hook_handle.remove()


# Usage:
attention_extractor = EATAttentionExtractorCorrected(model)

# Test with your sample
sample_audio, sample_labels = data.train_dataset[189]

# This should now properly show if attention is on padding vs actual content
attention_upsampled, attention_patches = attention_extractor.visualize_corrected_attention(
    sample_audio, 
    head_idx=0,
    save_path="corrected_attention_analysis.png"
)

attention_extractor.cleanup()