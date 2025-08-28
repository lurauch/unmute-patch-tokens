from typing import Optional, Tuple, Any
import math
import torch
from torch import nn
import torch.nn.functional as F


def get_2d_sincos_pos_embed(dim: int, grid_size: int, cls_token: bool = True) -> torch.Tensor:
    """
    Build 2D sine-cosine positional embeddings as a fixed (non-trainable) buffer.
    Returns [1, (1 + grid_size*grid_size), dim] if cls_token else [1, grid_size*grid_size, dim].
    """
    assert dim % 4 == 0, "dim must be divisible by 4 for 2D sin-cos."
    # Create grid of positions
    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(grid_h, grid_w, indexing="ij"), dim=0)  # [2, Gh, Gw]
    grid = grid.reshape(2, 1, grid_size * grid_size)  # [2, 1, N]

    # Frequencies
    omega = torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)
    omega = 1.0 / (10000 ** omega)  # [dim/4]

    pos_h = grid[0].transpose(0, 1)  # [1, N]
    pos_w = grid[1].transpose(0, 1)  # [1, N]

    out = []
    for pos in (pos_h, pos_w):
        pos = pos * omega  # [1, N, dim/4] via broadcasting later
        pos = pos.unsqueeze(-1)  # [1, N, dim/4, 1]
        # sin and cos on last axis
        sin = torch.sin(pos.squeeze(-1))  # [1, N, dim/4]
        cos = torch.cos(pos.squeeze(-1))  # [1, N, dim/4]
        out += [sin, cos]

    # concat along last dim -> [1, N, dim]
    pe = torch.cat(out, dim=-1)
    if cls_token:
        pe = torch.cat([torch.zeros(1, 1, dim, dtype=pe.dtype), pe], dim=1)
    return pe  # [1, N(+1), dim]


class SingleHeadSelfAttention(nn.Module):
    """
    Simple single-head self-attention (batch_first) used only as an optional
    pre-processing step in SA-AbMILP. Keeps dimensionality (D -> D).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        y, _ = self.attn(x, x, x, need_weights=False)
        return y


class AbMILP(nn.Module):
    """
    Selective Aggregation via Attention-based Multiple Instance Learning Pooling (AbMILP).

    - Matches the paper’s Selective Aggregation when self_attention_apply_to="none".
    - SA-AbMILP when self_attention_apply_to in {"map","both"} (a light single-head self-attn pre-step).
    - Scores each token with a tiny predictor t: R^D -> R, softmax over tokens, weighted sum -> global vector.
    - No learnable queries and W_V effectively identity (pool original or self-attended tokens).

    Args:
        dim:           token or channel dimension D.
        out_features:  number of output classes.
        self_attention_apply_to: "none" | "map" | "both"
            - "none": scorer sees raw tokens, pool raw tokens.
            - "map": scorer sees self-attended tokens, pool raw tokens.
            - "both": scorer sees self-attended tokens, pool self-attended tokens.
        activation:    "tanh" or "relu" for the scorer MLP.
        depth:         depth of the scorer MLP (>=1). depth=1 = single Linear(D->1).
        cond:          "none" or "pe" to add fixed 2D sin-cos positional embeddings to scorer input.
        content:       "all" (keep first token if present) or "patch" (drop first token).
        num_patches:   required if cond="pe". Should equal H*W if you pass maps, or N_patches if tokens.

    Input:
        x:  either [B, D, H, W] feature maps or [B, N, D] token sequences.
        cls: optional [B, D] or [B, 1, D] cls token to prepend when content="all".

    Returns:
        logits:   [B, out_features]
        attn_map: [B, N_used, 1] selection weights over tokens that were pooled
                  (N_used excludes cls when content="patch").
    """
    def __init__(
        self,
        dim: int,
        out_features: int,
        self_attention_apply_to: str = "none",  # "none" | "map" | "both"
        activation: str = "tanh",               # "tanh" | "relu"
        depth: int = 2,
        cond: str = "none",                     # "none" | "pe"
        content: str = "all",                   # "all" | "patch"
        num_patches: Optional[int] = None,
    ):
        super().__init__()
        assert self_attention_apply_to in {"none", "map", "both"}
        assert activation in {"tanh", "relu"}
        assert content in {"all", "patch"}
        if cond == "pe":
            assert num_patches is not None, "num_patches must be provided when cond='pe'"

        self.dim = dim
        self.out_features = out_features
        self.self_attention_apply_to = self_attention_apply_to
        self.cond = cond
        self.content = content

        # Optional pre self-attention
        self.self_attn = (
            SingleHeadSelfAttention(dim)
            if self.self_attention_apply_to != "none"
            else nn.Identity()
        )

        # Optional fixed positional encoding for the scorer input
        if self.cond == "pe":
            grid = int(round(num_patches ** 0.5))
            assert grid * grid == num_patches, "num_patches must be a perfect square for pe"
            pe = get_2d_sincos_pos_embed(dim, grid, cls_token=(content != "patch"))
            self.register_buffer("pos_embed", pe, persistent=False)  # [1, N, D]
        else:
            self.pos_embed = None

        # Tiny scorer t(z) -> scalar
        layers = []
        for _ in range(max(0, depth - 1)):
            layers.append(nn.Linear(dim, dim))
            layers.append(nn.Tanh() if activation == "tanh" else nn.ReLU())
        layers.append(nn.Linear(dim, 1))
        self.attention_predictor = nn.Sequential(*layers)

        # Final linear head on the pooled D-dim vector
        self.head = nn.Linear(dim, out_features, bias=False)

    @staticmethod
    def _to_tokens(x: torch.Tensor) -> torch.Tensor:
        # [B, D, H, W] -> [B, N, D] or pass-through if already [B, N, D]
        if x.dim() == 4:
            x = x.flatten(2).transpose(1, 2)
        elif x.dim() != 3:
            raise ValueError("x must be [B, D, H, W] or [B, N, D]")
        return x

    def _maybe_concat_cls(self, x: torch.Tensor, cls: Optional[torch.Tensor]) -> torch.Tensor:
        if cls is None:
            return x
        if cls.dim() == 2:
            cls = cls.unsqueeze(1)  # [B, 1, D]
        elif cls.dim() != 3 or cls.size(1) != 1:
            raise ValueError("cls must be [B, D] or [B, 1, D]")
        return torch.cat([cls, x], dim=1)  # [B, 1+N, D]

    def forward(self, x: torch.Tensor, cls: Optional[torch.Tensor] = None, **_: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1) ensure token layout
        x = self._to_tokens(x)  # [B, N, D]

        # 2) optionally prepend cls token if user provided it and we are keeping all tokens
        if cls is not None and self.content == "all":
            x = self._maybe_concat_cls(x, cls)  # [B, 1+N, D]

        # 3) optionally drop the first token to keep patches only
        if self.content == "patch" and x.size(1) >= 1:
            x = x[:, 1:]  # [B, N_patches, D]

        # 4) optional single-head self-attention pre-step
        x_attn = self.self_attn(x) if self.self_attention_apply_to != "none" else x

        # 5) choose what the scorer sees
        scorer_in = x_attn if self.self_attention_apply_to in {"map", "both"} else x

        # 6) optional positional conditioning (fixed, non-trainable)
        if self.pos_embed is not None:
            if self.pos_embed.size(1) != scorer_in.size(1):
                raise ValueError(
                    f"pos_embed length {self.pos_embed.size(1)} != token length {scorer_in.size(1)}. "
                    f"Check num_patches and content."
                )
            scorer_in = scorer_in + self.pos_embed  # broadcast [1, N, D]

        # 7) predict token scores and softmax over tokens
        attn_map = self.attention_predictor(scorer_in)  # [B, N, 1]
        attn_map = F.softmax(attn_map, dim=1)

        # 8) decide which stream to pool
        pooled_source = x_attn if self.self_attention_apply_to == "both" else x  # [B, N, D]
        z = (pooled_source * attn_map).sum(dim=1)  # [B, D]

        # 9) classifier
        logits = self.head(z)  # [B, C]
        return logits#, attn_map