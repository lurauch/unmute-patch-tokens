import math
from typing import Dict, List, Optional, Tuple
import warnings

import torch
from torch import nn
import torch.nn.functional as F



class Prototypical_multi(nn.Module):
    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        num_classes: int,
        topk_k: int = 1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes
        self.num_prototypes_total = self.num_prototypes_per_class * self.num_classes
        self.topk_k = topk_k
        self.input_vector_length = 64
        self.n_eps_channels = 2
        self.epsilon_val = 1e-4
        
        # Prototype vectors
        self.prototype_vectors = nn.Parameter(
            torch.randn(self.num_prototypes_total, dim, 1, 1) * 0.02
        )
               
        # Classification layer
        self.linear = nn.Linear(self.num_prototypes_total, num_classes)
        
        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def cos_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between input features and prototype vectors."""
        normalizing_factor = self.prototype_vectors.shape[-1] ** 0.5
        
        # Add epsilon channels to input
        epsilon_channel_x = torch.full(
            (x.shape[0], self.n_eps_channels, x.shape[2], x.shape[3]),
            self.epsilon_val,
            device=x.device,
            requires_grad=False,
        )
        x = torch.cat((x, epsilon_channel_x), dim=1)
        
        # Normalize input
        x_length = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True) + self.epsilon_val)
        x_normalized = (self.input_vector_length * x / x_length) / normalizing_factor
        
        # Add epsilon channels to prototypes
        epsilon_channel_p = torch.full(
            (self.prototype_vectors.shape[0], self.n_eps_channels, 1, 1),
            self.epsilon_val,
            device=self.prototype_vectors.device,
            requires_grad=False,
        )
        prototypes = torch.cat((self.prototype_vectors, epsilon_channel_p), dim=1)
        
        # Normalize prototypes
        prototype_length = torch.sqrt(
            torch.sum(prototypes**2, dim=1, keepdim=True) + self.epsilon_val
        )
        normalized_prototypes = prototypes / (prototype_length + self.epsilon_val)
        normalized_prototypes /= normalizing_factor
        
        # Compute cosine similarity via convolution
        activations = F.conv2d(x_normalized, normalized_prototypes)
        activations = activations / (self.input_vector_length * 1.01)
        
        return F.relu(activations)



    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply add-on layers
        #x = self.add_on_layers(x)
        
        # Compute prototype activations
        activations = self.cos_activation(x)
        
        # Global pooling with top-k
        batch_size, num_prototypes = activations.shape[:2]
        activations = activations.view(batch_size, num_prototypes, -1)
        
        # Use top-k pooling during training, max pooling during evaluation
        topk_k = self.topk_k if self.training else 1
        topk_activations, _ = torch.topk(activations, topk_k, dim=-1)
        pooled_activations = torch.mean(topk_activations, dim=-1)
        
        # Classification
        logits = self.linear(pooled_activations)
        return logits


# class Prototypical_multi_binarized(nn.Module):
#     def __init__(self, dim, num_prototypes, num_classes, topk_k=1):
#         super().__init__()
#         self.num_classes = num_classes
#         self.num_prototypes_per_class = num_prototypes
#         self.num_prototypes_total = num_prototypes * num_classes
#         self.topk_k = topk_k

#         # real‑valued weights: binarised on‑the‑fly
#         # 1x1 convolutional kernels 
#         self.prototype_vectors = nn.Parameter(torch.randn(
#             self.num_prototypes_total, dim, 1, 1) * 0.02)

#         self.linear = nn.Linear(self.num_prototypes_total, num_classes)

#     @staticmethod
#     def _binarise(x): 
#         # each weight becomes a single bit (positive 1 or negative 0)
#         # simple XOR computation instead of floating-point multiply
#         # built-in regulariser: prevents from memorising tiny numerical values in the training dta
#         # forward-value tensor (no gradients)
#         signed_val = (x >= 0).float() * 2.0 - 1.0 # +1/-1

#         # gradient-only tensor (value=0, grad=∂L/∂x)
#         grad_pass = x - x.detach()

#         # straight-through estimator: makes binarized snaps differentiable
#         # is the identity whn computing gradients, keeps using snapped +-1 in forward, otherwise the gradient would be flat
#         return signed_val - grad_pass 
#         #return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())

#     def forward(self, x):
#         # binarise prototypes for similarity
#         # during forward pass: binarized tensor of ±1
#         # during backward gradients flow to the master copy tensor
#         protos_bin = self._binarise(self.prototype_vectors)

#         # standard cosine similarity (activation)
#         x_norm = F.normalize(x, dim=1)
#         p_norm = F.normalize(protos_bin, dim=1)
#         act = F.conv2d(x_norm, p_norm)              # (B, P, H, W)

#         # pooling & classification as before
#         B, P, _, _ = act.shape
#         act = act.view(B, P, -1)
#         k = self.topk_k if self.training else 1

#         # top-k pooling: taking the mean of the k strongest hits
#         pooled = act.topk(k, dim=-1).values.mean(-1)
#         return self.linear(pooled)
    
class Prototypical_multi_binarized(nn.Module):
    """
    Multi-label friendly prototypical probe:
      - P = num_prototypes per class (J in the paper)
      - prototypes are grouped by class for clean explanations
      - binarised with STE (+ optional alpha scale)
      - class-specific non-negative combiner and bias init -2
    """
    def __init__(self, dim, num_prototypes, num_classes, topk_k=1):
        super().__init__()
        self.C = num_classes
        self.J = num_prototypes
        self.Ptot = self.C * self.J
        self.topk_k = topk_k

        # FP32 master weights -> binarised on-the-fly
        self.prototype_real = nn.Parameter(torch.randn(self.Ptot, dim, 1, 1) * 0.02)
        # Optional per-prototype scale (helps stability/accuracy)
        self.alpha = nn.Parameter(torch.ones(self.Ptot, 1, 1, 1))

        # Per-class non-negative combination of its J prototypes
        self.class_w_raw = nn.Parameter(torch.zeros(self.C, self.J))  # softplus -> >=0
        self.class_bias  = nn.Parameter(torch.full((self.C,), -2.0))  # good multi-label prior

    @staticmethod
    def _sign_ste(x):  # STE with correct "+" pass-through
        return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())

    def forward(self, x):
        # (1) binarise + (optional) alpha scale, then L2 normalise for cosine
        p_bin = self._sign_ste(self.prototype_real) * self.alpha
        x_n   = F.normalize(x, dim=1)
        p_n   = F.normalize(p_bin, dim=1)

        # (2) similarity maps for all prototypes
        act = F.conv2d(x_n, p_n)                          # (B, Ptot, H, W)

        # (3) top-k spatial pooling per prototype
        B, _, H, W = act.shape
        act = act.view(B, self.Ptot, -1)                  # (B, Ptot, HW)
        k = self.topk_k if self.training else 1
        proto_scores = act.topk(k, dim=-1).values.mean(-1)  # (B, Ptot)

        # (4) reshape to (B, C, J) and combine prototypes per class (non-negative)
        scores = proto_scores.view(B, self.C, self.J)     # (B, C, J)
        w_pos  = F.softplus(self.class_w_raw)             # >= 0
        logits = (scores * w_pos.unsqueeze(0)).sum(dim=-1) + self.class_bias  # (B, C)

        return logits


import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Prototypical_multi_binarized_scaled(nn.Module):
    """
    Drop-in replacement:
      - prototypes binarised with STE
      - per-prototype scale alpha (learnable)
      - same linear head and signature as original
    """
    def __init__(self, dim, num_prototypes, num_classes, topk_k=1):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes
        self.num_prototypes_total = num_prototypes * num_classes
        self.topk_k = topk_k

        # FP32 master weights -> binarised on-the-fly
        self.prototype_real = nn.Parameter(
            torch.randn(self.num_prototypes_total, dim, 1, 1) * 0.02
        )
        # per-prototype magnitude (helps recover fp32 capacity)
        self.alpha = nn.Parameter(torch.ones(self.num_prototypes_total, 1, 1, 1))

        # keep identical head for drop-in comparability
        self.linear = nn.Linear(self.num_prototypes_total, num_classes)

    @staticmethod
    def _sign_ste(x: torch.Tensor) -> torch.Tensor:
        # Forward: sign; Backward: identity (straight-through)
        return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # binarise + scale; cosine by L2-normalising channels
        p = self._sign_ste(self.prototype_real) * self.alpha
        x_n = F.normalize(x, dim=1)
        p_n = F.normalize(p,  dim=1)

        act = F.conv2d(x_n, p_n)                     # (B, P, H, W)

        # top-k spatial pooling per prototype
        B, P, H, W = act.shape
        act = act.view(B, P, -1)
        k = self.topk_k if self.training else 1
        proto_scores = act.topk(k, dim=-1).values.mean(-1)  # (B, P)

        # same linear head as original
        return self.linear(proto_scores)



# class Prototypical_multi_binarized(nn.Module):
#     """
#     Multi-label friendly:
#       - prototypes grouped per class (J per class)
#       - non-negative class combiner with bias~-2
#       - binarised with STE, optional alpha scale (enabled)
#       - same ctor signature; defines self.linear for compatibility
#     """
#     def __init__(self, dim, num_prototypes, num_classes, topk_k=1):
#         super().__init__()
#         self.num_classes = num_classes
#         self.num_prototypes_per_class = num_prototypes   # J
#         self.num_prototypes_total = num_prototypes * num_classes
#         self.topk_k = topk_k

#         # FP32 master -> binarised; alpha restores capacity
#         self.prototype_real = nn.Parameter(
#             torch.randn(self.num_prototypes_total, dim, 1, 1) * 0.02
#         )
#         self.alpha = nn.Parameter(torch.ones(self.num_prototypes_total, 1, 1, 1))

#         # Class-specific non-negative combiner over J prototypes
#         self.class_w_raw = nn.Parameter(torch.empty(num_classes, num_prototypes))
#         # initialise so softplus(raw) ≈ 1.0  (softplus^{-1}(1) ≈ 0.5413249)
#         with torch.no_grad():
#             self.class_w_raw.fill_(0.5413249)

#         # Bias prior for multi-label sparsity
#         self.class_bias = nn.Parameter(torch.full((num_classes,), -2.0))

#         # Keep a linear head for state_dict compatibility (not used)
#         self.linear = nn.Linear(self.num_prototypes_total, num_classes)

#     @staticmethod
#     def _sign_ste(x: torch.Tensor) -> torch.Tensor:
#         return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         p = self._sign_ste(self.prototype_real) * self.alpha
#         x_n = F.normalize(x, dim=1)
#         p_n = F.normalize(p,  dim=1)

#         act = F.conv2d(x_n, p_n)                         # (B, Ptot, H, W)

#         # top-k spatial pooling per prototype
#         B, P, H, W = act.shape
#         act = act.view(B, P, -1)
#         k = self.topk_k if self.training else 1
#         proto_scores = act.topk(k, dim=-1).values.mean(-1)   # (B, Ptot)

#         # group per class and combine with non-negative weights
#         scores = proto_scores.view(B, self.num_classes, self.num_prototypes_per_class)  # (B,C,J)
#         w_pos  = F.softplus(self.class_w_raw)                                            # (C,J) >= 0
#         logits = (scores * w_pos.unsqueeze(0)).sum(dim=-1) + self.class_bias            # (B,C)

#         return logits