# Core PyTorch
import torch 
import torch.nn as nn 
import os

import timm
import numpy as np
import json
from transformers import AutoModel, AutoFeatureExtractor
from omegaconf import OmegaConf
from torchmetrics import Accuracy, AveragePrecision, F1Score, Precision, Recall

from datasets import ClassLabel, Sequence, load_dataset, Audio, load_from_disk, DatasetDict

from data.utils import FeatureDataset, DinoTransforms, EATTransforms, BEATsTransforms, ASiTTransforms, DashengTransforms, MSMMAETransforms

from data.cifar10 import CIFAR10
from data.dopanim import Dopanim
from data.dtd import DTD
from data.coco17 import COCO17
from data.voc2007 import VOC2007
from data.coco14 import COCO14
from data.ade20k import ADE20K
from data.as20k import AS20K
from data.fsd50k import FSD50K
from data.desed import DESED
from data.urban_sed import URBANSED
from data.spass import SPASS
from data.esc50 import ESC50
from data.ks1 import KS1
from data.ks2 import KS2
from data.hsn import HSN
from data.nbp import NBP
from data.nes import NES
from data.per import PER
from data.pow import POW
from data.sne import SNE
from data.ssw import SSW
from data.uhh import UHH
from data.tiny_imagenet import TinyImageNet

from heads.linear import Linear
from heads.mlp import MLP
from heads.convprobe import ConvProbe
from heads.attentive import Attentive
from heads.simpool import SimPool
from heads.prototypical import Prototypical_multi
from heads.efficient_probing import EfficientProbing
from heads.abmilp import AbMILP
from heads.base import FeatureClassifier
from heads.utils import AsymmetricLossMultiLabel, AsymmetricPolyLossMultiLabel

image_multiclass_datasets = ['cifar10','dopanim', 'dtd', 'tiny_imagenet']
image_multilabel_datasets = ['coco14', 'voc2007', "coco17", "ade20k"]

audio_multiclass_datasets = ["esc50", "ks1", "ks2"]
audio_multilabel_datasets = ["as-20k", "fsd50k", "desed", "urban-sed", "spass", "hsn", "nbp", "nes", "per", "pow", "sne", "ssw", "uhh"]
audio_multilabel_birdset = ["hsn", "nbp", "nes", "per", "pow", "sne", "ssw", "uhh"]

audio_models = ["eat", "sslam", "amae", "beats", "asit", "dasheng", "bat_v1", "bat_v0", "msm_mae"]

def build_backbone(args):  
    if "dinov2" in args.backbone.name:
        torch_hub_dir = os.path.join(args.dataset.path, 'torch_hub_cache')
        torch.hub.set_dir(torch_hub_dir)
        if args.backbone.size == "small":
            backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        elif args.backbone.size == "large":
            backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
        else:
            raise NotImplementedError(f"Backbone size {args.backbone.size} not implemented")

    elif "imae" in args.backbone.name:
        timm_hub_dir = os.path.join(args.dataset.path, 'timm_hub_cache')
        if args.backbone.size == "base":
            backbone = timm.create_model("vit_base_patch16_224.mae", pretrained=True, cache_dir=timm_hub_dir)
        elif args.backbone.size == "large":
            backbone = timm.create_model("vit_large_patch16_224.mae", pretrained=True, cache_dir=timm_hub_dir)
        else:
            raise NotImplementedError(f"Backbone size {args.backbone.size} not implemented")
        backbone.reset_classifier(0) # remove head

    elif "capi" in args.backbone.name: 
        torch_hub_dir = os.path.join(args.dataset.path, 'torch_hub_cache')
        torch.hub.set_dir(torch_hub_dir)
        backbone = torch.hub.load('facebookresearch/capi:main', 'capi_vitl14_lvd')
    
    elif args.backbone.name == "eat_base" or args.backbone.name == "eat_large" or args.backbone.name == "eat_base_plus": 
        cache_dir = os.path.join(args.paths.model_path)

        model = AutoModel.from_pretrained(
            args.backbone.hf_name,
            cache_dir=cache_dir,
            trust_remote_code=True
        )

        backbone = model.eval()
    
    elif "dasheng" in args.backbone.name:         
        cache_dir = os.path.join(args.paths.model_path)
        
        model = AutoModel.from_pretrained(
            args.backbone.hf_name,  # e.g., "mispeech/dasheng-base"
            cache_dir=cache_dir,
            outputdim=None,
            trust_remote_code=True
        )
        
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            args.backbone.hf_name,
            cache_dir=cache_dir,
            trust_remote_code=True
        )
        
        # Store feature extractor in model for later use
        model.feature_extractor = feature_extractor
        backbone = model.eval()

    elif "sslam" in args.backbone.name: 

        cache_dir = os.path.join(args.paths.model_path)

        model = AutoModel.from_pretrained(
                "worstchan/EAT-base_epoch30_pretrain",
                cache_dir=cache_dir,
                trust_remote_code=True
            ) # load eat model as base

        def load_sslam_into_eat(
            eat_model,
            sslam_ckpt_path: str,
            use_ema: bool = False,   # set True if you decide _ema contains a *state dict*; here it seems not.
            strict_report: int = 20  # how many missing/unexpected keys to print
        ):
            try:
               raw = torch.load(sslam_ckpt_path, map_location="cpu", weights_only=False)
            except TypeError:
               raw = torch.load(sslam_ckpt_path, map_location="cpu")

            sd_in = raw["model"] if isinstance(raw["model"], dict) else raw["model"].state_dict()

            # If checkpoint stored EMA weights as a nested dict, optionally switch:
            if use_ema and isinstance(sd_in.get("_ema"), dict):
                sd_in = sd_in["_ema"]

            converted = {}

            for k, v in sd_in.items():
                # Normalize: handle checkpoints that include a "model." prefix
                k_norm = k[6:] if k.startswith("model.") else k

                # Skip decoder & EMA blobs and classification head
                if k_norm.startswith("modality_encoders.IMAGE.decoder."):
                    continue
                if k_norm == "_ema":
                    continue
                if k_norm.startswith("fc_norm") or k_norm.startswith("head"):
                    continue

                if k_norm.startswith("modality_encoders.IMAGE.extra_tokens"):
                    new_k = "model." + k_norm.replace("modality_encoders.IMAGE.", "")
                elif k_norm.startswith("modality_encoders.IMAGE.local_encoder."):
                    new_k = "model." + k_norm.replace("modality_encoders.IMAGE.", "")
                elif k_norm.startswith("modality_encoders.IMAGE.fixed_positional_encoder."):
                    new_k = "model." + k_norm.replace("modality_encoders.IMAGE.", "")
                elif k_norm.startswith("modality_encoders.IMAGE.context_encoder.norm."):
                    suffix = k_norm[len("modality_encoders.IMAGE.context_encoder.norm"):]
                    new_k = "model.pre_norm" + suffix
                elif k_norm.startswith("blocks."):
                    new_k = "model." + k_norm
                else:
                    print(f"[WARN] Skipping unrecognized key: {k}")
                    continue

                converted[new_k] = v

            eat_sd = eat_model.state_dict()

            # (Optional) Sanity check: ensure qkv tensor shapes align
            sample_qkv = next(k for k in converted if k.endswith("attn.qkv.weight"))
            if converted[sample_qkv].shape != eat_sd[sample_qkv].shape:
                raise ValueError(f"Shape mismatch for {sample_qkv}: "
                                f"{converted[sample_qkv].shape} vs EAT {eat_sd[sample_qkv].shape}")

            missing, unexpected = eat_model.load_state_dict(converted, strict=False)

            print(f"Loaded {args.backbone.name} -> EAT. Missing={len(missing)} Unexpected={len(unexpected)}")
            if missing:
                print("First missing:", missing[:strict_report])
            if unexpected:
                print("First unexpected:", unexpected[:strict_report])

            return eat_model, (missing, unexpected, converted)
        
        sslam_model,_ = load_sslam_into_eat(model, args.backbone.ckpt_path)
        backbone = sslam_model.eval()
    
    elif "amae" in args.backbone.name:                
        if args.backbone.size == "base":
            if "plus" in args.backbone.name:
                model = timm.create_model(
                    args.backbone.hf_name, 
                    pretrained=False)
                print(f"Loading {args.backbone.name} and overwriting with {args.backbone.ckpt_path}")
                ckpt = torch.load(args.backbone.ckpt_path, map_location="cpu", weights_only=False)
                missing_keys, unexpected_keys = model.load_state_dict(ckpt["model"], strict=False)
                if missing_keys:
                    print(f"Missing keys: {missing_keys}")
                if unexpected_keys:
                    print(f"Unexpected keys: {unexpected_keys}")
            else:
                print(f"Loading {args.backbone.name} directly from {args.backbone.hf_name}")
                model = timm.create_model(
                    args.backbone.hf_name, 
                    pretrained=True)
        else:
            raise NotImplementedError(f"Backbone size {args.backbone.size} not implemented")

        backbone = model.eval()
    
    elif "beats" in args.backbone.name: 
        from backbones.beats.BEATs import BEATs, BEATsConfig
        ckpt = torch.load(args.backbone.ckpt_path, map_location="cpu")
        model = BEATs(BEATsConfig(ckpt["cfg"]))
        model.load_state_dict(ckpt["model"])

        backbone = model.eval()
    
    elif "asit" in args.backbone.name: 
        from backbones.asit.vision_transformer import VisionTransformer
        ckpt_dir = args.backbone.ckpt_path
        
        ckpt = torch.load(ckpt_dir, map_location="cpu", weights_only=False)
        state_dict = ckpt["student"]
        
        # detect original training dimensions from checkpoint
        pos_embed_shape = None
        for key, value in state_dict.items():
            if key.endswith("pos_embed"):
                pos_embed_shape = value.shape
                break
        
        if pos_embed_shape:
            num_patches_orig = pos_embed_shape[1] - 1  # Subtract CLS token
            # For 296 patches = 8 × 37, audio_size = [128, 592]
            orig_h, orig_w = 8, num_patches_orig // 8
            orig_audio_size = [orig_h * 16, orig_w * 16]  # [128, 592]
        else:
            orig_audio_size = [128, 592]  # Fallback
        
        print(f"Detected original audio_size: {orig_audio_size}")
        
        # Initialize model with original training dimensions (not target)
        model = VisionTransformer(
            audio_size=orig_audio_size,  # og dimensions
            patch_size=[16, 16],
            in_chans=1,
            embed_dim=768,
            depth=12,
            num_heads=12,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.,
            attn_drop_rate=0.,
            drop_path_rate=0.
        )
        
        # convert student keys to match model's expected keys
        model_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("module.backbone."):
                new_key = key.replace("module.backbone.", "")
                
                # Only handle patch embedding channel conversion
                if new_key == "patch_embed.proj.weight" and value.shape[1] == 3:
                    print(f"Converting patch_embed from {value.shape[1]} channels to 1 channel")
                    value = torch.sum(value, dim=1).unsqueeze(1)
                
                # Load pos_embed as-is, let runtime interpolation handle it
                model_state_dict[new_key] = value
        
        # Load without positional embedding interpolation
        missing_keys, unexpected_keys = model.load_state_dict(model_state_dict, strict=False)
        
        print(f"Loaded ASiT student backbone with original audio_size={orig_audio_size}")
        print(f"Missing keys: {len(missing_keys)}")
        print(f"Unexpected keys: {len(unexpected_keys)}")
        
        backbone = model.eval()

    elif args.backbone.name == "bat_v1":
        from backbones.bat.vit import ViT
        from backbones.bat.vit import load_bat_audioset_pretrained_state
        
        model = ViT(
            input_shape=(1024, 128),
            patch_size=(16, 16),
            dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4,
            qkv_bias=True,
            drop_path_rate=0.,
            pos_trainable=False,
            layer_norm_first=False,
            use_rope=True,
            pre_norm=True
        )

        model = load_bat_audioset_pretrained_state(model, args.backbone.ckpt_path)
        backbone = model.eval()
    
    elif args.backbone.name == "bat_v0":
        from backbones.bat.vit import ViT
        from backbones.bat.vit import load_bat_audioset_pretrained_state

        model = ViT(
            input_shape=(1024, 128),
            patch_size=(16, 16),
            dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4,
            qkv_bias=True,
            drop_path_rate=0.,
            pos_trainable=False,
            layer_norm_first=False,
            use_rope=False,
            pre_norm=True
        )

        model = load_bat_audioset_pretrained_state(model, args.backbone.ckpt_path)
        backbone = model.eval()

    elif "msm_mae" in args.backbone.name:
        from backbones.msm_mae.models_mae import mae_vit_base_patch16x16
        
        # Get input size from config
        input_size = tuple(args.backbone.input_size) if hasattr(args.backbone, 'input_size') else (80, 512)
        
        # Load pre-trained weights if checkpoint path is provided
        if hasattr(args.backbone, 'ckpt_path') and os.path.exists(args.backbone.ckpt_path):
            print(f"Loading MSM-MAE checkpoint from {args.backbone.ckpt_path}")
            try:
                checkpoint = torch.load(args.backbone.ckpt_path, map_location="cpu", weights_only=False)
            except TypeError:
                checkpoint = torch.load(args.backbone.ckpt_path, map_location="cpu")
            
            # Handle different checkpoint formats
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Check if checkpoint was trained with CLS token by looking at pos_embed shape
            pos_embed_shape = state_dict['pos_embed'].shape[1] if 'pos_embed' in state_dict else None
            num_patches = (input_size[0] // 16) * (input_size[1] // 16)  # 16x16 patches
            has_cls_in_checkpoint = pos_embed_shape == (num_patches + 1) if pos_embed_shape else False
            
            print(f"Checkpoint trained with CLS token: {has_cls_in_checkpoint}")
            print(f"Number of patches: {num_patches}, pos_embed shape in checkpoint: {pos_embed_shape}")
            
            # Initialize model WITH CLS token if checkpoint has it
            # We'll remove it later for downstream tasks
            model = mae_vit_base_patch16x16(
                img_size=input_size,
                in_chans=1,
                norm_pix_loss=False,
                use_cls_token=has_cls_in_checkpoint  # Match checkpoint
            )
            
            # Load state dict (decoder weights will be missing, which is expected)
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            
            # It's expected to have missing decoder keys for downstream tasks
            decoder_missing = [k for k in missing_keys if 'decoder' in k or 'mask_token' in k]
            other_missing = [k for k in missing_keys if k not in decoder_missing]
            
            if other_missing:
                print(f"Warning: Missing keys (non-decoder): {other_missing[:10]}")
            if unexpected_keys:
                print(f"Warning: Unexpected keys: {unexpected_keys[:10]}")
            
            print(f"Successfully loaded MSM-MAE weights from {args.backbone.ckpt_path}")
            print(f"  Decoder keys missing (expected): {len(decoder_missing)}")
        else:
            print(f"No checkpoint found at {args.backbone.ckpt_path if hasattr(args.backbone, 'ckpt_path') else 'N/A'}")
            print("Using randomly initialized MSM-MAE model")
            # Initialize without CLS token for random init
            model = mae_vit_base_patch16x16(
                img_size=input_size,
                in_chans=1,
                norm_pix_loss=False,
                use_cls_token=False
            )
        
        # Wrap model to return only encoder output
        class MSMMAEWrapper(nn.Module):
            def __init__(self, mae_model):
                super().__init__()
                self.mae = mae_model
                
            def forward(self, x):
                # Forward through encoder only (mask_ratio=0 means no masking)
                latent, _, _ = self.mae.forward_encoder(x, mask_ratio=0)
                # latent shape: [B, num_patches(+1 if cls), embed_dim]
                
                if self.mae.use_cls_token:
                    # Remove CLS token and use mean pooling over patches
                    patch_features = latent[:, 1:]  # Remove CLS token
                    return patch_features.mean(dim=1)  # [B, embed_dim]
                else:
                    # No CLS token, use mean pooling over all patches
                    return latent.mean(dim=1)  # [B, embed_dim]
        
        backbone = MSMMAEWrapper(model).eval()

    else: 
        raise NotImplementedError(f"Backbone {args.backbone.name} not implemented")
    return backbone


def build_dataset(args):

    # check if we are using precache features
    using_precache = bool(
        args.dataset.cache_features and args.dataset.precache_path)

    if using_precache:
        # skip backbone/dataset loading 
        print("Using precached features, skipping backbone and datasetloading")

        validate_precache_path(args.dataset.precache_path, args.backbone.name, args.dataset.name)

        precache_dir = args.dataset.precache_path
        available_splits = {}
        
        for split in ["train", "valid", "test"]:
            split_path = os.path.join(precache_dir, f"{split}.pth")
            if os.path.exists(split_path):
                available_splits[split] = split_path
                print(f"Found {split} split at: {split_path}")
        
        if "train" not in available_splits:
            print(f"Required train.pth not found in {precache_dir}")
        if "valid" not in available_splits:
            print(f"Required valid.pth not found in {precache_dir}")
        if "test" not in available_splits:
            print(f"Required test.pth not found in {precache_dir}")

        train_ds = FeatureDataset.from_precache(
            precache_path=available_splits["train"],
            load_ram=args.dataset.load_ram,
        )

        test_ds = FeatureDataset.from_precache(
            precache_path=available_splits["test"],
            load_ram=args.dataset.load_ram,
        )
        
        num_classes = len(train_ds.labels[0]) if len(train_ds.labels[0].shape) > 0 else int(max(train_ds.labels)) + 1

        return train_ds, test_ds, num_classes

    else:
        backbone = build_backbone(args)

        if args.dataset.name in image_multiclass_datasets or args.dataset.name in image_multilabel_datasets:
            data = build_image_data(args)
        elif args.dataset.name in audio_multilabel_datasets or args.dataset.name in audio_multiclass_datasets:
            data = build_audio_data(args)
        else:
            raise NotImplementedError(f"Dataset {args.dataset.name} not implemented")

        if args.dataset.cache_features: 
            train_ds = FeatureDataset(
                backbone, 
                data.train_dataset,
                cache=args.dataset.cache_features, 
                cache_dir=args.dataset.path, 
                feature_map=args.dataset.feature_map, 
                name=args.backbone.name,
                name_dataset=args.dataset.name,
                load_ram=args.dataset.load_ram,
                )
            test_ds = FeatureDataset(
                backbone, 
                data.test_dataset,
                cache=args.dataset.cache_features, 
                cache_dir=args.dataset.path, 
                feature_map=args.dataset.feature_map, 
                name=args.backbone.name,
                name_dataset=args.dataset.name,
                )
            num_classes = data.num_classes

        else:
            train_ds = data.train_dataset
            test_ds = data.test_dataset
            num_classes = data.num_classes

        return train_ds, test_ds, num_classes 


def build_image_data(args):
    if "dinov2" in args.backbone.name:
        #transforms = DinoTransforms(size=(256, 256))
        transforms = DinoTransforms(size=256, center_crop_size=224)
    elif "imae" in args.backbone.name:
        transforms = DinoTransforms(size=256, center_crop_size=224)
    elif "capi" in args.backbone.name:
        transforms = DinoTransforms(size=256, center_crop_size=224)
    else:
        transforms = None
        print("No transformrs for this backbone")
    
    if args.dataset.name == 'cifar10':
        data = CIFAR10(args.dataset.path, transforms=transforms)
    elif args.dataset.name == "dopanim":
        data = Dopanim(args.dataset.path, transforms=transforms)
    elif args.dataset.name == 'dtd':
        data = DTD(args.dataset.path, transforms=transforms)
    elif args.dataset.name == 'voc2007':
        data = VOC2007(args.dataset.path, transforms=transforms)
    elif args.dataset.name == 'coco14':
        data = COCO14(args.dataset.path, transforms=transforms)
    elif args.dataset.name == 'coco17':
        data = COCO17(args.dataset.path, transforms=transforms)
    elif args.dataset.name == 'ade20k':
        data = ADE20K(args.dataset.path, transforms=transforms)
    elif args.dataset.name == 'tiny_imagenet':
        dataset = load_dataset("zh-plus/tiny-imagenet", cache_dir=args.dataset.hf_cache_path)
        dataset.set_format(columns=args.dataset.columns, output_all_columns=False)
        data = TinyImageNet(dataset, transforms=transforms)
    else:
        raise NotImplementedError()
    return data

def build_audio_data(args):
    if any(model in args.backbone.name for model in audio_models):
        if "beats" in args.backbone.name:
            transforms = BEATsTransforms(
                target_length=args.backbone.target_length,
                sample_rate=args.backbone.sample_rate,
            )
        
        elif "asit" in args.backbone.name:
            transforms = ASiTTransforms(
                target_length=args.backbone.target_length,
                sample_rate=args.backbone.sample_rate,
                norm_mean=args.backbone.norm_mean,
                norm_std=args.backbone.norm_std
            )
        elif "dasheng" in args.backbone.name:
            transforms = DashengTransforms(
                target_length=args.backbone.target_length,
                sample_rate=args.backbone.sample_rate,
            )
        elif "bat_v1" in args.backbone.name or "bat_v0" in args.backbone.name: 
            transforms = BATTransforms(
                target_length=args.backbone.target_length,
                sample_rate=args.backbone.sample_rate,
            )
        elif "msm_mae" in args.backbone.name:
            transforms = MSMMAETransforms(
                target_length=args.backbone.target_length,
                sample_rate=args.backbone.sample_rate,
                n_mels=args.backbone.n_mels,
                norm_mean=args.backbone.norm_mean,
                norm_std=args.backbone.norm_std
            )
        else: #eat, sslam, amae
            transforms = EATTransforms(
                target_length=args.backbone.target_length,
                sample_rate=args.backbone.sample_rate,
                norm_mean=args.backbone.norm_mean,
                norm_std=args.backbone.norm_std
            )
    else:
        raise NotImplementedError(f"No transforms implemented for backbone {args.backbone.name}")
    
    # checking for huggingface cached dataset first 
    if hasattr(args.dataset, 'save_to_disk_path') and args.dataset.save_to_disk_path is not None:
        print(f"Loading dataset directly from HuggingFace disk save: {args.dataset.save_to_disk_path}")
        dataset = load_from_disk(args.dataset.save_to_disk_path)
        dataset.set_format("torch", columns=args.dataset.columns, output_all_columns=False)
        dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=True))

        if args.dataset.name in audio_multilabel_birdset:
            dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=False))
            mix_aug = args.dataset.mix_augment if hasattr(args.dataset, 'mix_augment') else None

        if args.dataset.name == "as-20k":
            data = AS20K(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
        elif args.dataset.name == "fsd50k":
            data = FSD50K(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
        elif args.dataset.name == "desed":
            data = DESED(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
        elif args.dataset.name == "urban-sed":
            data = URBANSED(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
        elif args.dataset.name == "spass":
            data = SPASS(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
        elif args.dataset.name == "esc50":
            data = ESC50(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg )
        elif args.dataset.name == "ks1":
            data = KS1(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
        elif args.dataset.name == "ks2":
            data = KS2(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
        elif args.dataset.name == "hsn":
            data = HSN(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        elif args.dataset.name == "nbp":
            data = NBP(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        elif args.dataset.name == "nes":
            data = NES(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        elif args.dataset.name == "per":
            data = PER(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        elif args.dataset.name == "pow":
            data = POW(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        elif args.dataset.name == "sne":
            data = SNE(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        elif args.dataset.name == "ssw":
            data = SSW(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        elif args.dataset.name == "uhh":
            data = UHH(dataset, transforms=transforms, mix_augment=mix_aug, replications=args.dataset.replications)
        else:
            raise NotImplementedError(f"Dataset {args.dataset.name} not implemented")
        
    else:
        if args.dataset.name == "as-20k":
            data = build_as20k_data(args, transforms)
        
        elif args.dataset.name == "fsd50k":
            data = build_fsd50k_data(args, transforms)
        
        elif args.dataset.name == "esc50":
            data = build_esc50_data(args, transforms)
        
        elif args.dataset.name == "ks1":
            print("not working")

        elif args.dataset.name == "ks2":
            dataset = load_dataset("danjacobellis/speech_commands_v2", cache_dir=args.dataset.hf_cache_path, num_proc=3)
            dataset = dataset.cast_column("opus", Audio(sampling_rate=16_000, decode=True))
            dataset = dataset.rename_column("opus", "audio")
            dataset.set_format(type="torch", columns=args.dataset.columns, output_all_columns=False)

            subset_size = 20_000
            if len(dataset["train"]) > subset_size:
                import torch
                indices = torch.randperm(len(dataset["train"]))[:subset_size]
                dataset["train"] = dataset["train"].select(indices.tolist())
                print(f"Using subset of KS2 training data: {len(dataset['train'])} samples")
            data = KS2(dataset, transforms=transforms)

        elif args.dataset.name in ["desed", "urban-sed", "spass"]: 
            if args.dataset.save_to_disk_path is not None:
                dataset = load_from_disk(args.dataset.save_to_disk_path)
            else:
                dataset = load_dataset(args.dataset.hf_name, cache_dir=args.dataset.hf_cache_path, num_proc=5)

            dataset.set_format("torch", columns=args.dataset.columns, output_all_columns=False)
            dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=True))

            if args.dataset.name == "desed":
                data = DESED(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
            elif args.dataset.name == "urban-sed":
                data = URBANSED(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)
            elif args.dataset.name == "spass":
                data = SPASS(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)

        else:
            raise NotImplementedError(f"Dataset {args.dataset.name} not implemented")
            
    return data

def build_model(args, num_features, num_classes):
    if args.head.name == "linear":
        head = Linear(num_features, num_classes)
    elif args.head.name == "linear_concat":
        if "beats" in args.backbone.name:
            n_features = num_features*62*8
        elif "dasheng" in args.backbone.name:
            n_features = num_features*250*1
        else:
            n_features = num_features*64*8
        head = nn.Linear(n_features, num_classes) 
    elif args.head.name == "mlp":
        head = MLP(num_features, 512, num_classes) #TODO
    elif args.head.name == "mlp_concat":
        if "beats" in args.backbone.name:
            n_features = num_features*62*8
        elif "dasheng" in args.backbone.name:
            n_features = num_features*250*1
        else:
            n_features = num_features*64*8
        head = MLP(n_features, 512, num_classes)
        
    elif args.head.name == "convprobe":
        head = ConvProbe(num_features, num_classes)
    elif args.head.name == "attentive":
        head = Attentive(
            dim = num_features,
            out_features = num_classes,
            num_heads = 12,
            num_queries = 1,
            use_batch_norm = True,
            qkv_bias = False,
            linear_bias = False,
            average_pool = True)
    elif args.head.name == "efficient_probing":
        head = EfficientProbing(
            dim = num_features,
            out_features = num_classes,
            num_heads = 1,
            qkv_bias = False,
            qk_scale = None,
            num_queries = 1,
            d_out = 1)
    elif args.head.name == "prototypical":
        head = Prototypical_multi(
                dim=num_features,
                num_prototypes=args.head.num_prototypes,
                num_classes=num_classes,
                topk_k=getattr(args.head, 'topk_k', 1),
                #add_on_layers_type=getattr(args.head, 'add_on_layers_type', 'upsample'),
            )
    elif args.head.name == "simpool":
        head = SimPool(
            dim=num_features,
            out_features=num_classes,
            qkv_bias=False,
            qk_scale=None,
        )
    
    elif args.head.name == "abmilp":
        head = AbMILP(
            dim = num_features,
            out_features = num_classes,
            self_attention_apply_to = "map",
            activation = "relu",
            depth = 2,
            cond = "none",
            content = "all",
            num_patches = None,
        )

    elif args.head.name == "prototypical_binarized":
        from heads.prototypical import Prototypical_multi_binarized
        head = Prototypical_multi_binarized(
            dim=num_features,
            num_prototypes=args.head.num_prototypes,
            num_classes=num_classes,
            topk_k=getattr(args.head, 'topk_k', 1),
        )
    elif args.head.name == "prototypical_binarized_simple":
        from heads.prototypical import Prototypical_multi_binarized_simple
        head = Prototypical_multi_binarized_simple(
            dim=num_features,
            num_prototypes=args.head.num_prototypes,
            num_classes=num_classes,
            topk_k=getattr(args.head, 'topk_k', 1),
        )
    elif args.head.name == "prototypical_binarized_simple_cls":
        from heads.prototypical import Prototypical_multi_binarized_simple
        head = Prototypical_multi_binarized_simple(
            dim=num_features,
            num_prototypes=args.head.num_prototypes,
            num_classes=num_classes,
            topk_k=getattr(args.head, 'topk_k', 1),
        )
    elif args.head.name == "prototypical_simple":
        from heads.prototypical import Prototypical_multi_simple
        head = Prototypical_multi_simple(
            dim=num_features,
            num_prototypes=args.head.num_prototypes,
            num_classes=num_classes,
            topk_k=getattr(args.head, 'topk_k', 1),
        )
    elif args.head.name == "linear_preserve":
        from heads.linear_preserve import LinearPreserve
        if "dasheng" in args.backbone.name:
            num_freq_patches = 1
        else:
            num_freq_patches = 8
        head = LinearPreserve(
            in_features=num_features,
            out_features=num_classes,
            num_freq_patches=num_freq_patches,
        )

    else:
        raise NotImplementedError()
    

    if "prototypical" in args.head.name:
         param_groups = [
            {'params': [p for n, p in head.named_parameters() if 'prototype_vectors' in n], 
             'lr': args.optimizer.prototype_lr},
            {'params': [p for n, p in head.named_parameters() if 'prototype_vectors' not in n], 
             'lr': args.optimizer.lr}
        ]       
    
    else:
        param_groups = [{'params': head.parameters(), 'lr': args.optimizer.lr}]

    if args.optimizer.name == "SGD":
        optimizer = torch.optim.SGD(
            param_groups, 
            momentum=args.optimizer.momentum, 
            weight_decay=args.optimizer.weight_decay)
    elif args.optimizer.name == "AdamW":
        optimizer = torch.optim.AdamW(
            param_groups, 
            weight_decay=args.optimizer.weight_decay)
    else:
        raise NotImplementedError(f"Optimizer {args.optimizer.name} not implemented")
    
    train_metrics = None

    if args.dataset.name in image_multilabel_datasets or args.dataset.name in audio_multilabel_datasets:
        val_metrics = {
            "map": AveragePrecision(
                task="multilabel",
                num_labels=num_classes,
                average="macro"
            ),
        }

        loss = AsymmetricLossMultiLabel()
    else:
        val_metrics = Accuracy(task="multiclass", num_classes=num_classes)
        loss = nn.CrossEntropyLoss()

    model = FeatureClassifier(
        head, 
        criterion = loss,
        optimizer = optimizer, 
        lr_scheduler=args.head.lr_scheduler,
        scheduler_interval=args.head.scheduler_interval,
        use_patch_features=args.head.use_patch_features,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        orthogonality_loss=getattr(args.head, 'orthogonality_loss', False)
    )
    
    return model

def flatten_cfg(cfg, parent_key='', sep='.'):
    """Flatten nested OmegaConf config for MLflow logging"""
    items = []
    for k, v in cfg.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, OmegaConf):
            items.extend(flatten_cfg(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def one_hot_encode(batch, columns, num_classes):
    label_list = [y for y in batch[columns[1]]]
    
    # Use numpy instead of torch for caching
    class_one_hot_matrix = np.zeros((len(label_list), num_classes), dtype=np.float32)
    
    for class_idx, indices in enumerate(label_list):
        class_one_hot_matrix[class_idx, indices] = 1.0
    
    return {columns[1]: class_one_hot_matrix}


def validate_precache_path(path: str, backbone_name: str, dataset_name: str, split: str = ""):
    """Validate that a precache path contains the expected backbone and dataset names.
    
    Args:
        path: The precache path to validate
        backbone_name: Expected backbone name (e.g., 'eat_large')
        dataset_name: Expected dataset name (e.g., 'FSD50K')
        split: Optional split name for error messages ('train' or 'test')
    
    Raises:
        ValueError: If backbone or dataset name not found in path
    """
    path = path.lower()
    backbone_name = backbone_name.lower()
    dataset_name = dataset_name.lower()
    
    split_msg = f" ({split})" if split else ""
    
    if backbone_name not in path:
        raise ValueError(f"Backbone '{backbone_name}' not found in precache path{split_msg}: {path}")
    if dataset_name not in path:
        raise ValueError(f"Dataset '{dataset_name}' not found in precache path{split_msg}: {path}")


def build_as20k_data(args, transforms):
    """Build AS-20K dataset from HuggingFace."""
    dataset = load_dataset("agkphysics/AudioSet", "balanced", cache_dir=args.dataset.hf_cache_path, trust_remote_code=True)
    
    with open(args.dataset.ontology_path, "r") as f: 
        ontology = json.load(f)
    num_classes = len(ontology)
    label_names = list(ontology.keys())
    class_label = Sequence(ClassLabel(num_classes=num_classes, names=label_names))

    dataset = dataset.cast_column("human_labels", class_label)

    column_list = list(args.dataset.columns)
    
    dataset = dataset.map(
        lambda batch: one_hot_encode(batch, column_list, num_classes), 
        batched=True, 
        batch_size=1000, 
        load_from_cache_file=True
    )

    # Remove corrupted rows from train and test splits
    rows_to_remove_dict = {
        "train": [15_759, 17_532],  # corrupted indices for train
        "test": [6_182],            # corrupted index for test
    }
    for split in dataset.keys():
        split_dataset = dataset[split]
        rows_to_remove = rows_to_remove_dict.get(split, [])
        if rows_to_remove:
            all_indices = list(range(len(split_dataset)))
            indices_to_keep = [i for i in all_indices if i not in rows_to_remove]
            dataset[split] = split_dataset.select(indices_to_keep)

    dataset.set_format("torch", columns=column_list, output_all_columns=False)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=True))
    #dataset.save_to_disk(os.path.join("/mnt/work/lrauch/protopaper/data/hf_cache/as20k/as20k_disk"))
    return AS20K(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)


def build_fsd50k_data(args, transforms):
    """Build FSD50K dataset from HuggingFace."""
    dataset = load_dataset("Chand0320/fsd50k_hf", cache_dir=args.dataset.hf_cache_path)

    with open(args.dataset.ontology_path, "r") as f:
        ontology = json.load(f)
    num_classes = len(ontology)
    label_names = list(ontology.keys())
    class_label = Sequence(ClassLabel(num_classes=num_classes, names=label_names))

    def convert_labels_to_indices(batch, label_to_idx):
        converted_labels = []
        for labels_str in batch['labels']:
            if isinstance(labels_str, str):
                label_names = [label.strip() for label in labels_str.split(',')]
                indices = [label_to_idx[label] for label in label_names if label in label_to_idx]
                converted_labels.append(indices)
            else:
                converted_labels.append([])
        return {'labels': converted_labels}
    
    dataset = dataset.map(
        lambda batch: convert_labels_to_indices(batch, ontology),
        batched=True,
        batch_size=1000,
        load_from_cache_file=True,
    )

    dataset = dataset.cast_column("labels", class_label)

    column_list = list(args.dataset.columns)

    dataset = dataset.map(
        lambda batch: one_hot_encode(batch, column_list, num_classes), 
        batched=True, 
        batch_size=1000, 
        load_from_cache_file=True
    )
    dataset.set_format("torch", columns=column_list, output_all_columns=False)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=True))
    #dataset.save_to_disk(os.path.join("/mnt/work/lrauch/protopaper/data/hf_cache/fsd50k/fsd50k_disk"))
    return FSD50K(dataset, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)


def build_esc50_data(args, transforms):
    """Build ESC50 dataset from HuggingFace with proper train/test split."""
    dataset = load_dataset(args.dataset.hf_name, cache_dir=args.dataset.hf_cache_path)
    columns = list(args.dataset.columns) if args.dataset.columns else ["audio", "target"]
    dataset.set_format("torch", columns=columns, output_all_columns=False)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=True))
    
    # Split the dataset based on fold
    train_dataset = dataset["train"].filter(lambda x: x["fold"] != 5)
    test_dataset = dataset["train"].filter(lambda x: x["fold"] == 5)

    ds_dict = DatasetDict({
        "train": train_dataset,
        "test": test_dataset,
    })
    
    #ds_dict.save_to_disk("/mnt/work/lrauch/protopaper/data/hf_cache/esc50/esc50_disk")
    return ESC50(ds_dict, transforms=transforms, fallback_ffmpeg=args.paths.fallback_ffmpeg)




def ensure_ks1_spc1(ds):
    CORE = ["yes","no","up","down","left","right","on","off","stop","go"]
    SPC1_NAMES = CORE + ["_unknown_", "_silence_"]  # 12 names
    # If already SPC-1 (12 names in correct order), do nothing
    lab = ds["train"].features["label"]
    if hasattr(lab, "names") and list(lab.names) == SPC1_NAMES:
        return ds

    # Build raw→SPC-1 map from whatever label set the disk snapshot has
    raw_names = lab.names
    name2idx = {n: i for i, n in enumerate(raw_names)}
    map_vec = np.full(len(raw_names), 10, dtype=np.int64)  # default -> _unknown_ = 10
    for new_id, name in enumerate(CORE):
        if name in name2idx:
            map_vec[name2idx[name]] = new_id
    if "_silence_" in name2idx:
        map_vec[name2idx["_silence_"]] = 11

    def map_batch(batch):
        lbl = np.asarray(batch["label"], dtype=np.int64)
        return {"label": map_vec[lbl].tolist()}

    nproc = min(8, os.cpu_count() or 1)
    for split in ds.keys():
        ds[split] = ds[split].map(
            map_batch, batched=True, batch_size=65536,
            num_proc=nproc, desc=f"KS1→SPC-1 ({split})"
        )

    # Set schema to 12-class ClassLabel (so downstream .features is correct)
    ds = ds.cast_column("label", ClassLabel(names=SPC1_NAMES))
    return ds