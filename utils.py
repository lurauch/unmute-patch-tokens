import torch 
import torch.nn as nn 

from datasets import 

image_datasets = ['cifar10']


def build_backbone(args):
    if args.dataset.backbone == "dinov2":
        backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    else: 
        raise NotImplementedError(f"Backbone {args.dataset.backbone} not implemented")
    return backbone


def build_dataset(args):
    backbone = build_backbone(args)

    if args.dataset.name in image_datasets: 
        data = build_image_data(args)


def build_image_data(args):
    transforms = DinoTransforms(size=(256, 256))
    if args.dataset.name == 'cifar10':
        data = dal_datasets.CIFAR10(args.dataset.path, transforms=transforms)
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

