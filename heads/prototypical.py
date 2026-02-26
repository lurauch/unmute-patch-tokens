import math
from typing import Dict, List, Optional, Tuple
import warnings

import torch
from torch import nn
import torch.nn.functional as F

class Prototypical_multi(nn.Module): # proto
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


class Prototypical_multi_binarized_simple(nn.Module): # protobin
    def __init__(self, dim, num_prototypes, num_classes, topk_k=1):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes
        self.num_prototypes_total = num_prototypes * num_classes
        self.topk_k = topk_k

        # real‑valued weights: binarised on‑the‑fly
        # 1x1 convolutional kernels 
        self.prototype_vectors = nn.Parameter(torch.randn(
            self.num_prototypes_total, dim, 1, 1) * 0.02)

        self.linear = nn.Linear(self.num_prototypes_total, num_classes)

    @staticmethod
    def _binarise(x): 
        # each weight becomes a single bit (positive 1 or negative 0)
        # simple XOR computation instead of floating-point multiply
        # built-in regulariser: prevents from memorising tiny numerical values in the training dta
        # forward-value tensor (no gradients)
        signed_val = (x >= 0).float() * 2.0 - 1.0 # +1/-1

        # gradient-only tensor (value=0, grad=∂L/∂x)
        grad_pass = x - x.detach()

        # straight-through estimator: makes binarized snaps differentiable
        # is the identity whn computing gradients, keeps using snapped +-1 in forward, otherwise the gradient would be flat
        return signed_val + grad_pass 
        #return (x >= 0).float() * 2.0 - 1.0 + (x - x.detach())

    def forward(self, x):
        if x.dim() == 2: #for cls-input
            x = x[:, :, None, None]
        # binarise prototypes for similarity
        # during forward pass: binarized tensor of ±1
        # during backward gradients flow to the master copy tensor
        protos_bin = self._binarise(self.prototype_vectors)

        # standard cosine similarity (activation)
        x_norm = F.normalize(x, dim=1)
        p_norm = F.normalize(protos_bin, dim=1)
        act = F.conv2d(x_norm, p_norm)              # (B, P, H, W)

        # pooling & classification as before
        B, P, _, _ = act.shape
        act = act.view(B, P, -1)
        k = self.topk_k if self.training else 1

        # top-k pooling: taking the mean of the k strongest hits
        pooled = act.topk(k, dim=-1).values.mean(-1)
        return self.linear(pooled)

class Prototypical_multi_simple(nn.Module): # protofloat
    def __init__(self, dim, num_prototypes, num_classes, topk_k=1):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes
        self.num_prototypes_total = num_prototypes * num_classes
        self.topk_k = topk_k

        # real‑valued weights: binarised on‑the‑fly
        # 1x1 convolutional kernels 
        self.prototype_vectors = nn.Parameter(torch.randn(
            self.num_prototypes_total, dim, 1, 1) * 0.02)

        self.linear = nn.Linear(self.num_prototypes_total, num_classes)

    def forward(self, x):
        if x.dim() == 2: #for cls-input
            x = x[:, :, None, None]
        
        # standard cosine similarity (activation) - NO BINARIZATION
        x_norm = F.normalize(x, dim=1)
        p_norm = F.normalize(self.prototype_vectors, dim=1)  # directly normalize, no _binarise()
        act = F.conv2d(x_norm, p_norm)              # (B, P, H, W)

        # pooling & classification as before
        B, P, _, _ = act.shape
        act = act.view(B, P, -1)
        k = self.topk_k if self.training else 1

        # top-k pooling: taking the mean of the k strongest hits
        pooled = act.topk(k, dim=-1).values.mean(-1)
        return self.linear(pooled)
        