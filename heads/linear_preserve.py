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
        if num_freq_patches == 1:
            self.layer = nn.Linear(in_features, out_features)
        else:
            # Linear layer concatenates frequency features
            self.layer = nn.Linear(in_features * num_freq_patches, out_features)
        #self.layer = nn.Linear(in_features * 64, out_features)
    
    def forward(self, x):
        # [B, D, time_patches, freq_patches]
        B, D, time_patches, freq_patches = x.shape
        
        # Special case for models with no frequency structure (e.g., Dasheng)
        if freq_patches == 1:
            # Just use mean pooling over time
            x = x.squeeze(-1)  # [B, D, time_patches]
            x = x.mean(dim=-1)  # [B, D]
        else:
            # Normal frequency-preserving aggregation
            x = x.permute(0, 2, 3, 1)  # [B, time_patches, freq_patches, D]
        
            #reshape to concatenate all frequency features per time step
            #[B, time_patches, freq_patches * features]
            x = x.reshape(B, time_patches, freq_patches * D)
            #x = x.reshape(B, freq_patches, time_patches * D)
            
            x = x.mean(dim=1)  # [B, freq_patches*D]
        
        logits = self.layer(x)  # [B, out_features]
        return logits