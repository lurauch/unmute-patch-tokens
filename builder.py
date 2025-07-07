import torch 
import torch.nn as nn 
import os
import timm
from data.utils import FeatureDataset, DinoTransforms
from data.cifar10 import CIFAR10
from data.dopanim import Dopanim
from data.dtd import DTD
from data.coco17 import COCO17
from data.voc2007 import VOC2007
from data.coco14 import COCO14
from heads.linear import Linear
from heads.mlp import MLP
from heads.attentive import Attentive
from heads.prototypical import Prototypical, Prototypical_multi
from heads.efficient_probing import EfficientProbing
from heads.base import ImageClassifier
from torchmetrics import Accuracy, AveragePrecision
from heads.utils import AsymmetricLossMultiLabel
from omegaconf import OmegaConf

image_multiclass_datasets = ['cifar10','dopanim', 'dtd']
image_multilabel_datasets = ['coco14', 'voc2007', "coco17"]


def build_backbone(args):  
    if args.backbone.name == "dinov2":
        torch_hub_dir = os.path.join(args.dataset.path, 'torch_hub_cache')
        torch.hub.set_dir(torch_hub_dir)
        backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    elif args.backbone.name == "imae":
        timm_hub_dir = os.path.join(args.dataset.path, 'timm_hub_cache')
        if args.backbone.size == "base":
            backbone = timm.create_model("vit_base_patch16_224.mae", pretrained=True, cache_dir=timm_hub_dir)
        elif args.backbone.size == "large":
            backbone = timm.create_model("vit_large_patch16_224.mae", pretrained=True, cache_dir=timm_hub_dir)
        else:
            raise NotImplementedError(f"Backbone size {args.backbone.size} not implemented")
        backbone.reset_classifier(0) # remove head
    elif args.backbone.name == "capi": 
        torch_hub_dir = os.path.join(args.dataset.path, 'torch_hub_cache')
        torch.hub.set_dir(torch_hub_dir)
        backbone = torch.hub.load('facebookresearch/capi:main', 'capi_vitl14_lvd')
    else: 
        raise NotImplementedError(f"Backbone {args.backbone.name} not implemented")
    return backbone


def build_dataset(args):
    backbone = build_backbone(args)

    if args.dataset.name in image_multiclass_datasets or args.dataset.name in image_multilabel_datasets:
        data = build_image_data(args)

        if args.dataset.cache_features: 
            train_ds = FeatureDataset(
                backbone, 
                data.train_dataset, 
                cache=True, 
                cache_dir=args.dataset.path, 
                feature_map=args.dataset.feature_map, 
                name=args.backbone.name,
                load_ram=args.dataset.load_ram)
            test_ds = FeatureDataset(
                backbone, 
                data.test_dataset,
                cache=True, 
                cache_dir=args.dataset.path, 
                feature_map=args.dataset.feature_map, 
                name=args.backbone.name)
        else:
            train_ds = data.train_dataset
            test_ds = data.test_dataset
        num_classes = data.num_classes

    return train_ds, test_ds, num_classes 


def build_image_data(args):
    if args.backbone.name == "dinov2":
        #transforms = DinoTransforms(size=(256, 256))
        transforms = DinoTransforms(size=256, center_crop_size=224)
    elif args.backbone.name == "imae":
        transforms = DinoTransforms(size=256, center_crop_size=224)
    elif args.backbone.name == "capi":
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
    else:
        raise NotImplementedError()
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
        if args.dataset.name in image_multilabel_datasets:
            head = Prototypical_multi(
                num_prototypes = args.head.num_prototypes,
                channels_prototypes = num_features,
                h_prototypes = 1,
                w_prototypes = 1,
                num_classes = num_classes,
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

    if args.dataset.name in image_multilabel_datasets:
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
        orthogonality_loss=args.head.orthogonality_loss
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


    
    