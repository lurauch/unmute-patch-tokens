import torch
import torch.nn as nn

class LinearPreserve(nn.Module):
    """
    Linear head with MSM-MAE frequency-preserving aggregation.
    Reference: Niizumi et al. "Masked Spectrogram Modeling using Masked Autoencoders" (2022)
    """
    def __init__(self, in_features, out_features, num_freq_patches, pool='mean'):
        super(LinearPreserve, self).__init__()
        self.num_freq_patches = num_freq_patches
        self.pool = pool
        
        # Linear layer concatenates frequency features
        self.layer = nn.Linear(in_features * num_freq_patches, out_features)
        #self.layer = nn.Linear(in_features * 64, out_features)
    
    def forward(self, x):
        # [B, D, time_patches, freq_patches]
        B, D, time_patches, freq_patches = x.shape
        
        x = x.permute(0, 2, 3, 1)  # [B, time_patches, freq_patches, D]
        #x = x.permute(0, 3, 2, 1)  # [B, freq_patches, time_patches, D]
        
        #reshape to concatenate all frequency features per time step
        #[B, time_patches, freq_patches * features]
        x = x.reshape(B, time_patches, freq_patches * D)
        #x = x.reshape(B, freq_patches, time_patches * D)
        
        x = x.mean(dim=1)  # [B, freq_patches*D]
        
        logits = self.layer(x)  # [B, out_features]
        return logits