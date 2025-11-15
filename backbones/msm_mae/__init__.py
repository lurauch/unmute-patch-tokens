"""
MSM-MAE (Masked Spectrogram Modeling using Masked Autoencoders)
Implementation based on https://github.com/nttcslab/msm-mae
"""

from .models_mae import (
    mae_vit_base_patch16x16,
    mae_vit_base_patch16x8,
    mae_vit_base_patch16x4,
    mae_vit_base_patch8x16,
    mae_vit_base_patch80x4,
    mae_vit_base_patch8x8,
    mae_vit_base_patch80x2,
    mae_vit_base_patch80x1,
    MaskedAutoencoderViT
)

__all__ = [
    'mae_vit_base_patch16x16',
    'mae_vit_base_patch16x8',
    'mae_vit_base_patch16x4',
    'mae_vit_base_patch8x16',
    'mae_vit_base_patch80x4',
    'mae_vit_base_patch8x8',
    'mae_vit_base_patch80x2',
    'mae_vit_base_patch80x1',
    'MaskedAutoencoderViT'
]

