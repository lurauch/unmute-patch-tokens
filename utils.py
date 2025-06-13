import torch 
import torch.nn as nn 
import os

from data.utils import FeatureDataset, DinoTransforms
from data.cifar10 import CIFAR10
from models.heads import Linear, MLP, Attentive, Prototypical
from models.base import ImageClassifier
from torchmetrics import Accuracy

image_datasets = ['cifar10']


def build_backbone(args):
    # Set custom torch hub directory to avoid re-downloading
    torch_hub_dir = os.path.join(args.dataset.path, 'torch_hub_cache')
    torch.hub.set_dir(torch_hub_dir)
    
    if args.dataset.backbone == "dinov2":
        backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    else: 
        raise NotImplementedError(f"Backbone {args.dataset.backbone} not implemented")
    return backbone


def build_dataset(args):
    backbone = build_backbone(args)

    if args.dataset.name in image_datasets: 
        data = build_image_data(args)

        if args.dataset.cache_features: 
            train_ds = FeatureDataset(backbone, data.train_dataset, cache=True, cache_dir=args.dataset.path, feature_map=args.dataset.feature_map)
            test_ds = FeatureDataset(backbone, data.test_dataset, cache=True, cache_dir=args.dataset.path, feature_map=args.dataset.feature_map)
        else:
            train_ds = data.train_dataset
            test_ds = data.test_dataset
        num_classes = data.num_classes

    return train_ds, test_ds, num_classes 



def build_image_data(args):
    transforms = DinoTransforms(size=(256, 256))
    if args.dataset.name == 'cifar10':
        data = CIFAR10(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'stl10':
    #     data = dal_datasets.STL10(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'snacks':
    #     data = dal_datasets.Snacks(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'dtd':
    #     data = dal_datasets.DTD(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'cifar100':
    #     data = dal_datasets.CIFAR100(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'food101':
    #     data = dal_datasets.Food101(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'flowers102':
    #     data = dal_datasets.Flowers102(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'stanford_dogs':
    #     data = dal_datasets.StanfordDogs(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'tiny_imagenet':
    #     data = dal_datasets.TinyImageNet(args.dataset.path, transforms=transforms)
    # elif args.dataset.name == 'imagenet':
    #     data = dal_datasets.ImageNet(args.dataset.path, transforms=transforms)
    else:
        raise NotImplementedError()
    return data

def build_model(args, num_features, num_classes):
    if args.model.name == "linear":
        head = Linear(num_features, num_classes)
    elif args.model.name == "mlp":
        head = MLP(num_features, 512, num_classes) #TODO
    elif args.model.name == "attentive":
        head = Attentive(
            dim = num_features,
            out_features = num_classes,
            num_heads = 12,
            num_queries = 1,
            use_batch_norm = True,
            qkv_bias = False,
            linear_bias = False,
            average_pool = True)
    elif args.model.name == "prototypical":
        head = Prototypical(
            num_prototypes = 20,
            channels_prototypes = num_features,
            h_prototypes = 1,
            w_prototypes = 1,
            num_classes = num_classes,
        )
    else:
        raise NotImplementedError()
    

    if args.model.name == "prototypical":
         param_groups = [
            {'params': [p for n, p in head.named_parameters() if 'prototype_vectors' in n], 
             'lr': 0.04},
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
    val_metrics = Accuracy(task="multiclass", num_classes=num_classes)

    model = ImageClassifier(
        head, 
        criterion = nn.CrossEntropyLoss(),
        optimizer = optimizer, 
        lr_scheduler=args.model.lr_scheduler,
        scheduler_interval=args.model.scheduler_interval,
        use_patch_features=args.model.use_patch_features,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
    )
    
    return model




    
    