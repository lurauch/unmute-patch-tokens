import torchvision 
import os
import torch
from torch.utils.data import Dataset, DataLoader
import hashlib
import numpy as np
from tqdm import tqdm

def setup_rng(seed=None):
    """Returns a numpy random number generator. """
    if seed is None:
        rng = np.random.mtrand._rand
    else:
        rng = np.random.RandomState(seed)
    return rng


class FeatureDataset(Dataset):
    """A PyTorch Dataset that extracts and/or caches features from a given model and dataset."""

    def __init__(self, model, dataset, cache=False, cache_dir=None, batch_size=256,  num_workers=8, device='cuda', feature_map=True, name="dinov2", load_ram=True):
        """
        Args:
            model (nn.Module): A PyTorch model used to extract features.
            dataset (Dataset): A Dataset whose __getitem__ returns either:
                               - For vision: (image_tensor, label)
                               - For text: {'input_ids': ..., 'attention_mask': ..., 'label': ...}
            cache (bool): If True, save/load features to/from disk.
            cache_dir (str, optional): Directory where cached features are stored. If None, defaults to ~/.cache/feature_datasets.
            batch_size (int): Batch size for feature extraction.
            device (str): Device on which to run feature extraction ('cuda' or 'cpu').
            task (str, optional): Either "text" (for models expecting input_ids+attention_mask) or None (default for vision).
            feature_map (bool): If True, use the feature map of the model to extract features.
        """
        self.name = name

        if cache:
            if cache_dir is None:
                home_dir = os.path.expanduser('~')
                cache_dir = os.path.join(home_dir, '.cache', 'feature_datasets')
            os.makedirs(cache_dir, exist_ok=True)

            hash = self._create_hash(dataset, model, feature_map)
            file_name = os.path.join(cache_dir, hash + '.pth')

            if os.path.exists(file_name):
                print(f'Loading cached features from {file_name}, load on ram: {load_ram}')
                features, labels = torch.load(file_name, map_location='cpu', mmap=load_ram)
            else:
                features, labels = self._extract_features(
                    model=model,
                    dataset=dataset,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    device=device,
                    feature_map=feature_map,
                )
                print('Saving features to cache file', file_name)
                torch.save((features, labels), file_name)
        else:
            features, labels = self._extract_features(model, dataset, batch_size, num_workers, device, feature_map)

        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        if isinstance(self.features, dict):
            return len(self.features['cls_features'])
        return len(self.features)

    def __getitem__(self, idx: int):
        if isinstance(self.features, dict):
            return {
                'cls_features': self.features['cls_features'][idx],
                'patch_features': self.features['patch_features'][idx]
            }, self.labels[idx]
        return self.features[idx], self.labels[idx]

    def _create_hash(self, dataset, model, feature_map, num_hash_samples=50):
        """Creates an MD5 hash based on:
          - Number of samples in the dataset
          - Model's total number of parameters
          - A small subset of samples (to detect dataset changes)

        This helps to invalidate the cache whenever the dataset or model changes.
        """
        hasher = hashlib.md5()

        num_samples = len(dataset)
        hasher.update(str(num_samples).encode())

        num_parameters = sum([p.numel() for p in model.parameters()])
        hasher.update(str(model).encode())
        hasher.update(str(num_parameters).encode())
        hasher.update(str(feature_map).encode())

        indices_to_hash = range(0, num_samples, num_samples//num_hash_samples)
        for idx in indices_to_hash:
            sample = dataset[idx][0]
            hasher.update(str(sample).encode())
        return hasher.hexdigest()

    @torch.no_grad()
    def _extract_features(self, model, dataset, batch_size, num_workers, device, feature_map):
        print('Extracting features from model...')
        model.eval()
        model.to(device)

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        cls_features = []
        patch_features = []
        labels = []
        
        for batch in tqdm(dataloader):
            images = batch[0].to(device) # [batch_size, 3, 224, 224]
            
            if feature_map: 
                if self.name == "dinov2":
                    features = model.get_intermediate_layers(images, n=1, reshape=True, return_class_token=True, norm=True)[0]
                    cls_token = features[1] # [batch_size, hidden_dim]
                    patch_tokens = features[0] # [batch_size, hidden_dim, patch_h, patch_w]
                elif self.name == "imae":
                    features = model.forward_features(images)     
                    features_normed = model.norm(features)               
                    cls_token = features_normed[:, 0]                   
                    patch_tokens = features_normed[:, 1:] # [batch_size, h*w, hidden_dim]
                    # align with dino features (taken from dino repo), normal reshape problem with last batch
                    B, _, H, W = images.shape
                    ps = model.patch_embed.patch_size[0]  # typically 16
                    H_ps, W_ps = H // ps, W // ps
                    patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() # [batch_size, hidden_dim, 14, 14]  
                elif self.name == "capi": 
                    global_token, _, patch_tokens = model(images)
                    cls_token = global_token
                    patch_tokens = patch_tokens.permute(0,3,1,2) # [batch_size, hidden_dim, 16, 16]

                cls_features.append(cls_token.detach().cpu().half())
                patch_features.append(patch_tokens.detach().cpu().half())
            else:
                if self.name == "dinov2":
                    cls_token = model.forward_features(images)["x_norm_clstoken"]
                elif self.name == "imae": 
                    features = model.forward_features(images)     
                    features_normed = model.norm(features)               
                    cls_token = features_normed[:, 0]                   

                cls_features.append(cls_features.to('cpu'))
                patch_features.append(torch.empty(cls_features.size(0), 0, cls_features.size(-1)))  # empty patch features
                
            labels.append(batch[1].detach().cpu())
            del batch, cls_token, patch_tokens
            
        cls_features = torch.cat(cls_features)
        patch_features = torch.cat(patch_features)
        labels = torch.cat(labels)
        
        return {'cls_features': cls_features, 'patch_features': patch_features}, labels


class DinoTransforms():
    def __init__(self, size=None, center_crop_size=224):
        if size:
            # https://github.com/facebookresearch/dino/blob/main/eval_linear.py#L65-L70
            dino_mean = (0.485, 0.456, 0.406)
            dino_std = (0.229, 0.224, 0.225)
            self.transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize(size, interpolation=3),
                torchvision.transforms.CenterCrop(center_crop_size),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.size(0) != 3 else x),
                torchvision.transforms.Normalize(dino_mean, dino_std),
            ])
            
            self._train_transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize(size, interpolation=3),
                torchvision.transforms.RandomHorizontalFlip(p=0.5),  # Random horizontal flip
                torchvision.transforms.RandomRotation(degrees=15),   # Random rotation up to 15 degrees
                torchvision.transforms.CenterCrop(center_crop_size),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.size(0) != 3 else x),
                torchvision.transforms.Normalize(dino_mean, dino_std),
            ])
            self._train_transform = self.transform

        else:
            self.transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
            self._train_transform = self.transform

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def eval_transform(self):
        return self.transform

