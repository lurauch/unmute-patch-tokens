import torchvision 
import os
import torch
from torch.utils.data import Dataset, DataLoader
import hashlib
import numpy as np
from tqdm import tqdm
import torch, soundfile as sf
import io
import torchaudio

def setup_rng(seed=None):
    """Returns a numpy random number generator. """
    if seed is None:
        rng = np.random.mtrand._rand
    else:
        rng = np.random.RandomState(seed)
    return rng


class FeatureDataset(Dataset):
    """A PyTorch Dataset that extracts and/or caches features from a given model and dataset."""

    def __init__(
            self, 
            model, 
            dataset,
            cache=False, 
            cache_dir=None, 
            batch_size=256, 
            num_workers=8, 
            device='cuda', 
            feature_map=True, 
            name="dinov2", 
            name_dataset="unk",
            load_ram=True,
    ):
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
        self.name_dataset = name_dataset

        if cache:
            if cache_dir is None:
                home_dir = os.path.expanduser('~')
                cache_dir = os.path.join(home_dir, '.cache', 'feature_datasets')
            os.makedirs(cache_dir, exist_ok=True)

            hash = self._create_hash(dataset, model, feature_map)
            file_name = os.path.join(cache_dir, hash + f'_{self.name}_{self.name_dataset}.pth')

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

    @classmethod
    def from_precache(cls, precache_path, load_ram=True):
        """Create FeatureDataset directly from precached features."""
        print(f'Loading cached features from {precache_path}, load on ram: {load_ram}')
        features, labels = torch.load(precache_path, map_location='cpu', mmap=load_ram)
        
        instance = cls.__new__(cls)
        instance.features = features
        instance.labels = labels
        
        return instance
    
    def __len__(self) -> int:
        if isinstance(self.features, dict):
            return len(list(self.features.values())[0])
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
        print('Extracting features from model')
        model.eval()
        model.to(device)

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        cls_features = []
        patch_features = []
        labels = []
        
        for batch in tqdm(dataloader):
            if isinstance(batch[0], dict):
                # BEATs, processing in model
                audio_data = {
                    'waveform': batch[0]['waveform'].to(device),
                    'padding_mask': batch[0]['padding_mask'].to(device)
                }
                images = audio_data  
            else:
                # all others
                images = batch[0].to(device) # [batch_size, 3, 224, 224] for audio: [batch_size, 1, 1024, 128]            

            if feature_map: 
                if "dinov2" in self.name:
                    features = model.get_intermediate_layers(images, n=1, reshape=True, return_class_token=True, norm=True)[0]
                    cls_token = features[1] # [batch_size, hidden_dim]
                    patch_tokens = features[0] # [batch_size, hidden_dim, patch_h, patch_w]
                elif "imae" in self.name:
                    features = model.forward_features(images)     
                    features_normed = model.norm(features)               
                    cls_token = features_normed[:, 0]                   
                    patch_tokens = features_normed[:, 1:] # [batch_size, h*w, hidden_dim]
                    # align with dino features (taken from dino repo), normal reshape problem with last batch
                    B, _, H, W = images.shape
                    ps = model.patch_embed.patch_size[0]  # typically 16
                    H_ps, W_ps = H // ps, W // ps
                    patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() # [batch_size, hidden_dim, 14, 14]  
                elif "capi" in self.name: 
                    global_token, _, patch_tokens = model(images)
                    cls_token = global_token
                    patch_tokens = patch_tokens.permute(0,3,1,2) # [batch_size, hidden_dim, 16, 16]
                elif "eat_base" in self.name or "eat_large" in self.name or "sslam" in self.name:
                    features = model.extract_features(images) #normalization etc. is done in the model
                    cls_token = features[:,0]
                    patch_tokens = features[:,1:]
                    B, _, T, F = images.shape
                    ps = model.model.local_encoder.proj.kernel_size[0]
                    H_ps, W_ps = T // ps, F // ps #TODO CHECK!
                    patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() #batch, hidden_dim, 64, 8
                elif "amae" in self.name: 
                    features = model.forward_features(images)
                    cls_token = features[:,0]
                    patch_tokens = features[:,1:]
                    B, _, T, F = images.shape
                    ps = model.patch_embed.proj.kernel_size[0]
                    H_ps, W_ps = T // ps, F // ps #TODO CHECK!
                    patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() #batch, hidden_dim, 64, 8
                elif "beats" in self.name: 
                    wav = images['waveform']
                    padding_mask = images["padding_mask"]

                    features, _ = model.extract_features(wav, padding_mask=padding_mask)

                    cls_token = features.mean(dim=1)
                    patch_size = model.patch_embedding.kernel_size[0]  #16x16
                    
                    # BEATs internal mel-spec: 128 mel bins, with 10ms frame shift
                    # For 10s audio (160k samples at 16kHz) -> ~1000 time frames
                    # Calculate actual dimensions from the features
                    B, seq_len, D = features.shape
                    
                    # Mel-spectrogram dimensions after patch embedding
                    # We need to figure out H_patches and W_patches
                    mel_freq_bins = 128  # Fixed in BEATs
                    
                    # Estimate time frames from sequence length and patch size
                    # seq_len = (time_patches * freq_patches)
                    freq_patches = mel_freq_bins // patch_size  # 128 // 16 = 8
                    time_patches = seq_len // freq_patches
                    
                    # Reshape features back to spatial layout
                    patch_tokens = features.reshape(B, time_patches, freq_patches, D)
                    patch_tokens = patch_tokens.permute(0, 3, 1, 2).contiguous()  # [B, D, time_patches, freq_patches]
                
                elif "asit" in self.name: 
                    features = model.forward(images)
                    cls_token = features[:,0]
                    patch_tokens = features[:,1:]
                    B, _, T, F = images.shape
                    ps = model.patch_embed.proj.kernel_size[0]
                    H_ps, W_ps = T // ps, F // ps #TODO CHECK!
                    patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() #batch, hidden_dim, 64, 8
                
                elif "dasheng" in self.name: 
                    # Dasheng expects processed mel-spectrogram features
                    # The model includes a feature extractor that converts raw audio to mel-spec
                    
                    if hasattr(model, 'feature_extractor'):
                        # Convert tensor back to numpy for feature extractor if needed
                        if isinstance(images, torch.Tensor):
                            # Assuming images shape is [batch_size, 1, samples] or [batch_size, samples]
                            if images.dim() == 3:
                                audio_arrays = images.squeeze(1).cpu().numpy()  # Remove channel dim
                            else:
                                audio_arrays = images.cpu().numpy()
                            
                            # Process each audio in the batch
                            processed_inputs = []
                            for audio_array in audio_arrays:
                                inputs = model.feature_extractor(
                                    audio_array, 
                                    sampling_rate=16000,  # Dasheng expects 16kHz
                                    return_tensors="pt"
                                )
                                processed_inputs.append(inputs.input_values)
                            
                            # Stack all processed inputs
                            processed_tensor = torch.cat(processed_inputs, dim=0).to(device)
                        else:
                            processed_tensor = images
                    else:
                        # Fallback: assume images are already preprocessed mel-spectrograms
                        processed_tensor = images
                    
                    # Forward pass through Dasheng
                    with torch.no_grad():
                        outputs = model(input_values=processed_tensor)
                    
                    # Extract features according to Dasheng's output format
                    cls_token = outputs.logits  # Global pooled features [batch_size, 768]
                    patch_tokens = outputs.hidden_states  # Temporal patch features [batch_size, 25, 768]
                    
                    # IMPORTANT: Dasheng uses temporal chunking, not spatial patches
                    # The 25 tokens represent temporal chunks, not spatial patches
                    # For compatibility with your framework, we need to create a "pseudo-spatial" layout
                    
                    B, num_temporal_chunks, D = patch_tokens.shape  # [256, 25, 768]
                    
                    # Option 1: Treat as 1D temporal sequence with height=1
                    # This maintains the temporal nature while fitting the expected 4D format
                    patch_tokens = patch_tokens.unsqueeze(-1)  # [B, 25, 768, 1]
                    patch_tokens = patch_tokens.permute(0, 2, 1, 3).contiguous()  # [B, 768, 25, 1]
                
                elif "msm_mae" in self.name:
                    # MSM-MAE: extract encoder features
                    if hasattr(model, 'mae'):
                        mae_model = model.mae
                        # Forward through encoder (mask_ratio=0 means no masking)
                        latent, _, _ = mae_model.forward_encoder(images, mask_ratio=0)
                        # latent shape: [B, num_patches(+1 if cls), 768]
                        
                        if mae_model.use_cls_token:
                            # Has CLS token: separate it from patches
                            cls_token_raw = latent[:, 0]  # [B, 768]
                            patch_tokens_raw = latent[:, 1:]  # [B, num_patches, 768]  ← THIS IS 160 patches
                            # For downstream: use mean pooling instead of CLS
                            cls_token = patch_tokens_raw.mean(dim=1)  # [B, 768]
                        else:
                            # No CLS token: use mean pooling
                            cls_token = latent.mean(dim=1)  # [B, 768]
                            patch_tokens_raw = latent  # [B, num_patches, 768]
                        
                        # Reshape patch tokens to spatial layout
                        B, num_patches, D = patch_tokens_raw.shape  # ← Use patch_tokens_raw here!
                        H_ps, W_ps = mae_model.grid_size()  # e.g., (5, 32) for 80x512
                        
                        # [B, num_patches, D] -> [B, H_ps, W_ps, D] -> [B, D, H_ps, W_ps]
                        patch_tokens = patch_tokens_raw.reshape(B, H_ps, W_ps, D)  # ← Use patch_tokens_raw, not latent!
                        patch_tokens = patch_tokens.permute(0, 3, 1, 2).contiguous()  # [B, 768, 5, 32]
                    else:
                        raise ValueError("MSM-MAE model should be wrapped with MSMMAEWrapper")

                cls_features.append(cls_token.detach().cpu().half())
                patch_features.append(patch_tokens.detach().cpu().half())
            else: # not working yet
                if "dinov2" in self.name:
                    cls_token = model.forward_features(images)["x_norm_clstoken"]
                elif "imae" in self.name: 
                    features = model.forward_features(images)     
                    features_normed = model.norm(features)               
                    cls_token = features_normed[:, 0]                   
                elif "capi" in self.name:
                    cls_token,_,_ = model(images)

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

import soundfile as sf 
import torchaudio 
import numpy as np 

class EATTransforms():
    def __init__(self, target_length=1024, sample_rate=16000, norm_mean=-4.268, norm_std=4.569, augment=False):
        """
        Audio transforms for EAT (Efficient Audio Transformer) models
        
        Args:
            target_length (int): Target number of frames for mel-spectrogram (1024 for 10s audio)
            sample_rate (int): Target sample rate (16000 for EAT)
            norm_mean (float): Normalization mean for mel-spectrogram
            norm_std (float): Normalization std for mel-spectrogram
        """
        self.target_length = target_length
        self.sample_rate = sample_rate
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.augment = augment
    
    def __call__(self, audio_input):

        if isinstance(audio_input, str):
            # File path - load audio
            wav, sr = sf.read(audio_input)
            waveform = torch.tensor(wav).float()
        elif isinstance(audio_input, tuple):
            # Pre-loaded audio data as (waveform, sample_rate)
            waveform, sr = audio_input
            if not isinstance(waveform, torch.Tensor):
                waveform = torch.tensor(waveform).float()
        else:
            # If already a tensor 
            waveform = audio_input
            sr = self.sample_rate
        
        # Resample if needed
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
                
        # Normalize waveform
        waveform = waveform - waveform.mean()
        
        # Convert to mel-spectrogram
        mel = torchaudio.compliance.kaldi.fbank(
            waveform,
            htk_compat=True,
            sample_frequency=self.sample_rate,
            use_energy=False,
            window_type='hanning',
            num_mel_bins=128,
            dither=0.0,
            frame_shift=10
        ).unsqueeze(0)
        
        # Pad or truncate to target length
        n_frames = mel.shape[1]
        if n_frames < self.target_length:
            mel = torch.nn.ZeroPad2d((0, 0, 0, self.target_length - n_frames))(mel)
        else:
            mel = mel[:, :self.target_length, :]
        
        # Normalize mel-spectrogram
        mel = (mel - self.norm_mean) / (self.norm_std * 2) #1, T, F
        #mel = mel.unsqueeze(0)  # shape: [1, 1, T, F]
        
        return mel
        
    
    @property
    def train_transform(self):
        return EATTransforms(
            self.target_length, 
            self.sample_rate, 
            self.norm_mean, 
            self.norm_std, 
            augment=False
        )
    
    @property
    def eval_transform(self):
        return EATTransforms(
            self.target_length, 
            self.sample_rate, 
            self.norm_mean, 
            self.norm_std, 
            augment=False
        )
    


class BEATsTransforms():
    def __init__(self, target_length=160_000, sample_rate=16_000, augment=False):
        """
        Audio transforms for BEATs models - minimal preprocessing since BEATs handles mel-spec conversion internally
        
        Args:
            target_length (int): Target number of samples for waveform (160000 for 10s at 16kHz)
            sample_rate (int): Target sample rate (16000 for BEATs)
            augment (bool): Whether to apply data augmentation
        """
        self.target_length = target_length
        self.sample_rate = sample_rate
        self.augment = augment
    
    def __call__(self, audio_input):
        if isinstance(audio_input, str):
            # File path - load audio
            wav, sr = sf.read(audio_input)
            waveform = torch.tensor(wav).float()
        elif isinstance(audio_input, tuple):
            # Pre-loaded audio data as (waveform, sample_rate)
            waveform, sr = audio_input
            if not isinstance(waveform, torch.Tensor):
                waveform = torch.tensor(waveform).float()
        else:
            # If already a tensor 
            waveform = audio_input
            sr = self.sample_rate
        
        # Ensure waveform is 1D
        if waveform.dim() > 1:
            waveform = waveform.squeeze()
        
        # Resample if needed
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        # Pad or truncate to target length
        current_length = waveform.shape[0]
        if current_length < self.target_length:
            # Pad with zeros
            padding = self.target_length - current_length
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        else:
            # Truncate
            waveform = waveform[:self.target_length]
        
        # # Add batch dimension
        # waveform = waveform.unsqueeze(0)  # shape: [1, target_length]
        
        # Create padding mask (True for padding, False for real audio)
        padding_mask = torch.zeros(self.target_length).bool()
        if current_length < self.target_length:
            padding_mask[current_length:] = True
        
        return {
            'waveform': waveform,
            'padding_mask': padding_mask
        } 

        #return waveform
    
    @property
    def train_transform(self):
        return BEATsTransforms(
            self.target_length, 
            self.sample_rate, 
            augment=False  # Enable augmentation for training
        )
    
    @property
    def eval_transform(self):
        return BEATsTransforms(
            self.target_length, 
            self.sample_rate, 
            augment=False  # No augmentation for evaluation
        )
    

class ASiTTransforms():
    def __init__(self, target_length=1024, sample_rate=16000, norm_mean=-4.268, norm_std=4.569, augment=False):
        """
        Audio transforms for ASiT (Audio Spectrogram vIsion Transformer) models
        Matches the original ASiT paper preprocessing
        
        Args:
            target_length (int): Target number of frames for mel-spectrogram 
            sample_rate (int): Target sample rate (16000 for ASiT)
            norm_mean (float): Normalization mean for mel-spectrogram
            norm_std (float): Normalization std for mel-spectrogram
        """
        self.target_length = target_length
        self.sample_rate = sample_rate
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.augment = augment
        self.num_mel_bins = 128
    
    def _wav2fbank(self, waveform, n_frames_):
        """Convert waveform to fbank following ASiT paper exactly"""
        # Normalize waveform
        waveform = (waveform - waveform.mean())

        # Convert to mel-spectrogram - NOTE: no unsqueeze here!
        fbank = torchaudio.compliance.kaldi.fbank(
            waveform, 
            htk_compat=True, 
            sample_frequency=self.sample_rate, 
            use_energy=False,
            window_type='hanning', 
            num_mel_bins=self.num_mel_bins, 
            dither=0.0, 
            frame_shift=10
        )
        
        # fbank shape is [T, F] = [time, frequency]
        n_frames = fbank.shape[0]  # ASiT uses shape[0] for time dimension
        p = n_frames_ - n_frames

        # Cut and pad along time dimension (dimension 0)
        if p > 0:
            # Pad: (left, right, top, bottom) -> (0, 0, 0, p) pads bottom (time)
            m = torch.nn.ZeroPad2d((0, 0, 0, p))
            fbank = m(fbank)
        elif p < 0:
            # Crop
            fbank = fbank[0:n_frames_, :]

        return fbank  # Shape: [T, F]
    
    def __call__(self, audio_input):
        if isinstance(audio_input, str):
            # File path - load audio
            wav, sr = sf.read(audio_input)
            waveform = torch.tensor(wav).float().unsqueeze(0)  # Add batch dim
        elif isinstance(audio_input, tuple):
            # Pre-loaded audio data as (waveform, sample_rate)
            waveform, sr = audio_input
            if not isinstance(waveform, torch.Tensor):
                waveform = torch.tensor(waveform).float()
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
        else:
            # If already a tensor 
            waveform = audio_input
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            sr = self.sample_rate
        
        # Resample if needed
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        # Convert to fbank using ASiT's method
        fbank = self._wav2fbank(waveform, self.target_length)
        
        # Normalize mel-spectrogram (ASiT style)
        fbank = (fbank - self.norm_mean) / (self.norm_std * 2)
        
        # Add batch dimension to match expected input: [1, T, F]
        fbank = fbank.unsqueeze(0)  # Shape: [1, T, F]
        
        return fbank
    
    @property
    def train_transform(self):
        return ASiTTransforms(
            self.target_length, 
            self.sample_rate, 
            self.norm_mean,
            self.norm_std,
            augment=False  # Enable augmentation for training
        )
    
    @property
    def eval_transform(self):
        return ASiTTransforms(
            self.target_length, 
            self.sample_rate, 
            self.norm_mean,
            self.norm_std,      
            augment=False  # No augmentation for evaluation
        )

class DashengTransforms():
    def __init__(self, target_length=160_000, sample_rate=16_000, augment=False):
        """
        Audio transforms for Dasheng models - minimal preprocessing since Dasheng has its own feature extractor
        
        Args:
            target_length (int): Target number of samples for waveform (160000 for 10s at 16kHz)
            sample_rate (int): Target sample rate (16000 for Dasheng)
            augment (bool): Whether to apply data augmentation
        """
        self.target_length = target_length
        self.sample_rate = sample_rate
        self.augment = augment
    
    def __call__(self, audio_input):
        if isinstance(audio_input, str):
            # File path - load audio
            wav, sr = sf.read(audio_input)
            waveform = torch.tensor(wav).float()
        elif isinstance(audio_input, tuple):
            # Pre-loaded audio data as (waveform, sample_rate)
            waveform, sr = audio_input
            if not isinstance(waveform, torch.Tensor):
                waveform = torch.tensor(waveform).float()
        else:
            # If already a tensor 
            waveform = audio_input
            sr = self.sample_rate
        
        # Ensure waveform is 1D
        if waveform.dim() > 1:
            waveform = waveform.squeeze()
        
        # Resample if needed
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        # Pad or truncate to target length
        current_length = waveform.shape[0]
        if current_length < self.target_length:
            # Pad with zeros
            padding = self.target_length - current_length
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        else:
            # Truncate
            waveform = waveform[:self.target_length]
        
        # Return raw waveform for Dasheng's feature extractor to process
        return waveform
    
    @property
    def train_transform(self):
        return DashengTransforms(
            self.target_length, 
            self.sample_rate, 
            augment=False  # Enable augmentation for training if needed
        )
    
    @property
    def eval_transform(self):
        return DashengTransforms(
            self.target_length, 
            self.sample_rate, 
            augment=False  # No augmentation for evaluation
        )


class MSMMAETransforms():
    def __init__(self, target_length=512, sample_rate=16000, n_mels=80, norm_mean=-5.081, norm_std=4.007, augment=False):
        """
        Audio transforms for MSM-MAE (Masked Spectrogram Modeling) models
        
        Args:
            target_length (int): Target number of frames for mel-spectrogram (512 or 208)
            sample_rate (int): Target sample rate (16000 for MSM-MAE)
            n_mels (int): Number of mel bins (80 for MSM-MAE)
            norm_mean (float): Normalization mean for log-mel spectrogram
            norm_std (float): Normalization std for log-mel spectrogram
            augment (bool): Whether to apply data augmentation
        """
        self.target_length = target_length
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.augment = augment
        
        # MSM-MAE uses specific mel spectrogram settings
        # hop_length=160 corresponds to 10ms at 16kHz
        # n_fft=400 corresponds to 25ms window at 16kHz
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
            f_min=0,
            f_max=sample_rate // 2,
        )
    
    def __call__(self, audio_input):
        if isinstance(audio_input, str):
            # File path - load audio
            wav, sr = sf.read(audio_input)
            waveform = torch.tensor(wav).float()
        elif isinstance(audio_input, tuple):
            # Pre-loaded audio data as (waveform, sample_rate)
            waveform, sr = audio_input
            if not isinstance(waveform, torch.Tensor):
                waveform = torch.tensor(waveform).float()
        else:
            # If already a tensor 
            waveform = audio_input
            sr = self.sample_rate
        
        # Ensure waveform is 1D
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0)  # Convert stereo to mono
        
        # Resample if needed
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        # Compute mel spectrogram
        mel_spec = self.mel_transform(waveform)  # Shape: [n_mels, time]
        
        # Convert to log scale (add small epsilon to avoid log(0))
        log_mel = torch.log(mel_spec + 1e-6)
        
        # Pad or truncate to target length along time dimension
        if log_mel.shape[-1] < self.target_length:
            pad = self.target_length - log_mel.shape[-1]
            log_mel = torch.nn.functional.pad(log_mel, (0, pad))
        else:
            log_mel = log_mel[..., :self.target_length]
        
        # Normalize log-mel spectrogram
        log_mel = (log_mel - self.norm_mean) / (self.norm_std * 2)
        
        # Add channel dimension: [n_mels, time] -> [1, n_mels, time]
        log_mel = log_mel.unsqueeze(0)
        
        return log_mel
    
    @property
    def train_transform(self):
        return MSMMAETransforms(
            self.target_length, 
            self.sample_rate,
            self.n_mels,
            self.norm_mean, 
            self.norm_std, 
            augment=False
        )
    
    @property
    def eval_transform(self):
        return MSMMAETransforms(
            self.target_length, 
            self.sample_rate,
            self.n_mels,
            self.norm_mean, 
            self.norm_std, 
            augment=False
        )

def extract_waveform(audio_obj):
    # Extract file path and desired sample rate from TorchCodec object
    target_sr = audio_obj._desired_sample_rate
            
    # Try to read from bytes first (more reliable), then fallback to path
    if hasattr(audio_obj, '_hf_encoded') and 'bytes' in audio_obj._hf_encoded:
        # Read from bytes using BytesIO
        audio_bytes = audio_obj._hf_encoded['bytes']
        wav, original_sr = sf.read(io.BytesIO(audio_bytes))
    elif hasattr(audio_obj, '_hf_encoded') and 'path' in audio_obj._hf_encoded:
        # Read from file path
        file_path = audio_obj._hf_encoded['path']
        wav, original_sr = sf.read(file_path)
    else:
        raise ValueError("Cannot extract audio data from TorchCodec object")
    
    waveform = torch.as_tensor(wav).float() #(441001,)

    if waveform.dim() > 1: # mono
        if waveform.shape[0] < waveform.shape[1]:
            # shape like [2, 44100] - channels first
            waveform = waveform.mean(dim=0)
        else:
            # shape like [44100, 2] - channels last  
            waveform = waveform.mean(dim=1)
    
    # Resample if needed
    if original_sr != target_sr:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0) #(1, 441001)
        waveform = torchaudio.functional.resample(waveform, original_sr, target_sr)
        waveform = waveform.squeeze(0)
    
    return waveform.unsqueeze(0) #before: [16_000]

import numpy as np
import soundfile as sf
import torch

def extract_birdset(filepath: str,
                    target_sr: int = 16000,
                    mode: str = "train",
                    window_s: float = 5.0,
                    event=None) -> torch.Tensor:
    """
    Load audio using soundfile from an absolute filepath.

    - mode == 'train' and event == (start, end): returns a 5s (configurable) window centered on the event.
    - mode == 'train' and no event: returns the first window_s seconds (padded if shorter).
    - mode in {'val', 'test'}: returns full clip.
    Returns a float tensor of shape [1, T] at target_sr.
    """
    def _resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
        if sr_in == sr_out:
            return x.astype(np.float32, copy=False)
        n_out = int(round(len(x) * sr_out / sr_in))
        xi = np.linspace(0, len(x), n_out, endpoint=False)
        return np.interp(xi, np.arange(len(x)), x).astype(np.float32)

    def _to_mono(wav: np.ndarray) -> np.ndarray:
        if wav.ndim == 2:
            return wav.mean(axis=1).astype(np.float32, copy=False)
        return wav.astype(np.float32, copy=False)

    if mode == "train":
        with sf.SoundFile(filepath) as f:
            orig_sr = f.samplerate
            n_frames = len(f)
            total_s = n_frames / float(orig_sr)

            dur = float(window_s)
            if event is not None and len(event) == 2:
                s, e = float(event[0]), float(event[1])
                mid = 0.5 * (s + e)
                start_s = max(0.0, mid - 0.5 * dur)
            else:
                start_s = 0.0

            if start_s + dur > total_s:
                start_s = max(0.0, total_s - dur)

            start_frame = int(round(start_s * orig_sr))
            frames = int(round(dur * orig_sr))
            f.seek(start_frame)
            wav = f.read(frames, dtype="float32", always_2d=False)

        wav = _to_mono(wav)
        if orig_sr != target_sr:
            wav = _resample_linear(wav, orig_sr, target_sr)

        target_frames = int(round(window_s * target_sr))
        if len(wav) > target_frames:
            wav = wav[:target_frames]
        elif len(wav) < target_frames:
            wav = np.pad(wav, (0, target_frames - len(wav)), mode="constant")

        return torch.from_numpy(wav).float().unsqueeze(0)

    # val/test: full clip
    with sf.SoundFile(filepath) as f:
        orig_sr = f.samplerate
        wav = f.read(dtype="float32", always_2d=False)

    wav = _to_mono(wav)
    if orig_sr != target_sr:
        wav = _resample_linear(wav, orig_sr, target_sr)

    return torch.from_numpy(wav).float().unsqueeze(0)


