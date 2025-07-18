import torch 
import torch.nn as nn 
import os
import timm
from data.utils import FeatureDataset, DinoTransforms, EATTransforms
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
from heads.linear import Linear
from heads.mlp import MLP
from heads.attentive import Attentive
from heads.prototypical import Prototypical, Prototypical_multi
from heads.efficient_probing import EfficientProbing
from heads.base import ImageClassifier
from torchmetrics import Accuracy, AveragePrecision
from heads.utils import AsymmetricLossMultiLabel, AsymmetricPolyLossMultiLabel
from omegaconf import OmegaConf
from transformers import AutoModel
from datasets import ClassLabel, Sequence, load_dataset, Audio
import json
import numpy as np
from datasets import load_from_disk

image_multiclass_datasets = ['cifar10','dopanim', 'dtd']
image_multilabel_datasets = ['coco14', 'voc2007', "coco17", "ade20k"]
audio_multilabel_datasets = ["AS-20k", "FSD50K", "desed"]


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
    
    elif "eat" in args.backbone.name: 
        cache_dir = os.path.join(args.dataset.path, "huggingface_cache")

        if args.backbone.size == "base":
            model = AutoModel.from_pretrained(
                "worstchan/EAT-base_epoch30_pretrain",
                cache_dir=cache_dir,
                trust_remote_code=True
            )
        elif args.backbone.size == "large":
            model = AutoModel.from_pretrained(
                "worstchan/EAT-large_epoch20_pretrain",
                cache_dir=cache_dir,
                trust_remote_code=True
            )

        backbone = model.eval()

    else: 
        raise NotImplementedError(f"Backbone {args.backbone.name} not implemented")
    return backbone


def build_dataset(args):
    backbone = build_backbone(args)

    if args.dataset.name in image_multiclass_datasets or args.dataset.name in image_multilabel_datasets:
        data = build_image_data(args)
    elif args.dataset.name in audio_multilabel_datasets:
        data = build_audio_data(args)
    else:
        raise NotImplementedError(f"Dataset {args.dataset.name} not implemented")
    
    if args.dataset.cache_features: 
        train_ds = FeatureDataset(
            backbone, 
            getattr(data, 'train_dataset', None),
            cache=args.dataset.cache_features, 
            cache_dir=args.dataset.path, 
            feature_map=args.dataset.feature_map, 
            name=args.backbone.name,
            name_dataset=args.dataset.name,
            load_ram=args.dataset.load_ram,
            precache_path=getattr(args, 'precache_path_train', None),
            )
        test_ds = FeatureDataset(
            backbone, 
            getattr(data, 'test_dataset', None),
            cache=args.dataset.cache_features, 
            cache_dir=args.dataset.path, 
            feature_map=args.dataset.feature_map, 
            name=args.backbone.name,
            name_dataset=args.dataset.name,
            precache_path=getattr(args, 'precache_path_test', None),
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
    else:
        raise NotImplementedError()
    return data

def build_audio_data(args):
    if "eat" in args.backbone.name:
        transforms = EATTransforms(
            target_length=args.backbone.target_length,
            sample_rate=args.backbone.sample_rate,
            norm_mean=args.backbone.norm_mean,
            norm_std=args.backbone.norm_std
        )
    else:
        raise NotImplementedError(f"No transforms implemented for backbone {args.backbone.name}")
    
    if args.get("precache_path_train") and args.get("precache_path_test"):
        if args.dataset.name == "AS-20k":
            num_classes = 527
        elif args.dataset.name == "FSD50K":
            num_classes = 200
        else:
            raise NotImplementedError(f"Unknown dataset: {args.dataset.name}")
        data = type("DummyData", (), {})()
        data.num_classes = num_classes
        print(f'Embeddings are loaded from cache directly!')

    else:
        if args.dataset.name == "AS-20k":
            columns = ["audio", "human_labels"]
            cache_dir = "/home/lrauch/projects/birdMAE/data/audioset_balanced"
            dataset = load_dataset("agkphysics/AudioSet", cache_dir=cache_dir)
            
            with open("/home/lrauch/projects/birdMAE/data/audioset_ontology_custom527.json", "r") as f: #TODO
                ontology = json.load(f)
            num_classes = len(ontology)
            label_names = list(ontology.keys())
            class_label = Sequence(ClassLabel(num_classes=num_classes, names=label_names))

            dataset = dataset.cast_column("human_labels", class_label)
            
            dataset = dataset.map(
                lambda batch: one_hot_encode(batch, columns, num_classes), 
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

            dataset.set_format("torch", columns=columns, output_all_columns=False)
            dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, mono=True, decode=True))
            data = AS20K(dataset, transforms=transforms)
        
        elif args.dataset.name == "FSD50K":
            columns = ["audio", "labels"]
            cache_dir = "/mnt/lrauch/datasets/FSD50k"
            dataset = load_dataset("Chand0320/fsd50k_hf", cache_dir=cache_dir)

            with open("/home/datasets/huggingface_cache/fsd50k_ontology.json", "r") as f: #TODO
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

            dataset = dataset.map(
                lambda batch: one_hot_encode(batch, columns, num_classes), 
                batched=True, 
                batch_size=1000, 
                load_from_cache_file=True
            )
            dataset.set_format("torch", columns=columns, output_all_columns=False)
            dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=True))
            data = FSD50K(dataset, transforms=transforms)

            # dataset = dataset.map(
            #     lambda batch: one_hot_encode(batch, columns, num_classes), 
            #     batched=True, 
            #     batch_size=1000, 
            #     load_from_cache_file=True
            # )

        elif args.dataset.name == "desed":
            columns = ["audio", "labels"]

            cache_dir = "/home/datasets/IDMT-FL/desed_multilabel_hf"
            dataset = load_from_disk(cache_dir)

            dataset.set_format("torch", columns=columns, output_all_columns=False)
            dataset = dataset.cast_column("audio", Audio(sampling_rate=args.backbone.sample_rate, decode=True))

            data = DESED(dataset, transforms=transforms)
            
        else:
            raise NotImplementedError(f"Dataset {args.dataset.name} not implemented")
        
    return data

def build_model(args, num_features, num_classes):
    if args.head.name == "linear":
        head = Linear(num_features, num_classes)
    elif args.head.name == "mlp":
        head = MLP(num_features, 512, num_classes) #TODO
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
        if args.dataset.name in image_multilabel_datasets or args.dataset.name in audio_multilabel_datasets:
            # head = Prototypical_multi(
            #     num_prototypes = args.head.num_prototypes,
            #     channels_prototypes = num_features,
            #     h_prototypes = 1,
            #     w_prototypes = 1,
            #     num_classes = num_classes,
            # )
            head = Prototypical_multi(
                dim=num_features,
                num_prototypes=args.head.num_prototypes,
                num_classes=num_classes,
                topk_k=getattr(args.head, 'topk_k', 1),
                #add_on_layers_type=getattr(args.head, 'add_on_layers_type', 'upsample'),
            )
        else:
            head = Prototypical(
                num_prototypes = 15,
                channels_prototypes = num_features,
                h_prototypes = 1,
                w_prototypes = 1,
                num_classes = num_classes,
            )
    else:
        raise NotImplementedError()
    

    if args.head.name == "prototypical":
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
        val_metrics = AveragePrecision(
            task="multilabel",
            num_labels=num_classes,
            average="macro",
            )
        loss = AsymmetricLossMultiLabel()
    else:
        val_metrics = Accuracy(task="multiclass", num_classes=num_classes)
        loss = nn.CrossEntropyLoss()

    model = ImageClassifier(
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

        