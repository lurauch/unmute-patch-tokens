import torch
import torch.nn as nn

class SimPool(nn.Module):
    def __init__(self, dim, out_features, qkv_bias=False, qk_scale=None):
        super().__init__()
        head_dim = dim
        self.scale = qk_scale or head_dim ** -0.5
        
        self.norm_patches = nn.LayerNorm(dim, eps=1e-6)
        
        # Final classification layer
        self.linear = nn.Linear(dim, out_features)

    def prepare_input(self, x):
        if len(x.shape) == 4:  # CNN format: (B, d, H, W)
            B, d, H, W = x.shape
            x = x.reshape(B, d, H*W).permute(0, 2, 1)  # (B, H*W, d)
        return x

    def forward(self, x, return_attn=False):
        # Prepare input - convert to (B, N, D) format
        x = self.prepare_input(x)
        
        # Apply layer normalization
        x_norm = self.norm_patches(x)
        
        # Data-dependent query: global average of input features
        q = x_norm.mean(dim=1, keepdim=True)  # (B, 1, D)
        
        # Compute attention (no key/value projections, WV = identity)
        attn_logits = torch.matmul(q, x_norm.transpose(-2, -1)) * self.scale  # (B, 1, N)
        attn = torch.softmax(attn_logits, dim=-1)  # (B, 1, N)
        
        # Aggregate features (WV = identity, so values are just x_norm)
        aggregated = torch.matmul(attn, x_norm).squeeze(1)  # (B, D)
        
        # Apply classification layer
        out = self.linear(aggregated)
        
        if return_attn:
            return out, attn
        else:
            return out