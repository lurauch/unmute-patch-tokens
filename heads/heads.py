import torch.nn as nn
import torch.nn.functional as F
import torch 

class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super(Linear, self).__init__()
        self.layer = nn.Linear(in_features, out_features)
    
    def forward(self, x):
        logits = self.layer(x)
        return logits


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super(MLP, self).__init__()
        self.layer1 = nn.Linear(in_features, hidden_features)
        self.layer2 = nn.Linear(hidden_features, out_features)
        self.activation = nn.ReLU()
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x 
    


class ConvProbe(nn.Module):
    """
    A lightweight convolutional probe for frozen feature maps.

    This probe is designed to operate on the token-level feature maps from
    vision transformers (ViTs). It reshapes the sequence of patch tokens into a 
    2D grid and applies a small CNN to produce class logits.

    Args:
        embed_dim (int): The embedding dimension of the input features (e.g., 768).
        num_classes (int): The number of output classes.
        hidden_dim (int, optional): The number of channels in the hidden conv layer. 
                                    Defaults to embed_dim.
        drop_rate (float, optional): Dropout rate. Defaults to 0.0.
    """
    def __init__(self, embed_dim, num_classes, hidden_dim=None, drop_rate=0.0):
        super(ConvProbe, self).__init__()
        
        hidden_dim = hidden_dim or embed_dim

        # This layer aggregates local patch information.
        self.conv1 = nn.Conv2d(
            in_channels=embed_dim, 
            out_channels=hidden_dim, 
            kernel_size=3, 
            padding=1 # Use padding to preserve spatial dimensions
        )
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(drop_rate)
        
        # This 1x1 conv acts as a classifier, mapping each spatial location 
        # to a class score.
        self.conv2 = nn.Conv2d(
            in_channels=hidden_dim, 
            out_channels=num_classes, 
            kernel_size=1
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input feature tensor of shape 
                              (batch_size, num_tokens, embed_dim).
                              `num_tokens` is assumed to include the [CLS] token,
                              which will be discarded.
        
        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes).
        """
        # We expect input of shape (B, N, D) from the ViT backbone.
        # N = number of tokens (e.g., 197 for 14x14 patches + 1 CLS token)
        # D = embedding dimension (e.g., 768)
        
        # 1. Discard the [CLS] token (assumed to be at index 0)
        x_patches = x[:, 1:, :] # Shape: (B, N-1, D)
        
        # 2. Reshape the patch tokens into a 2D feature map
        # Calculate grid size (e.g., for 196 tokens, H=W=14)
        num_patches = x_patches.shape[1]
        height = width = int(num_patches**0.5)
        
        # Reshape to (B, H, W, D)
        x_reshaped = x_patches.view(x.shape[0], height, width, -1)
        
        # Permute to the (B, D, H, W) format expected by PyTorch Conv2d layers
        x_permuted = x_reshaped.permute(0, 3, 1, 2).contiguous()
        
        # 3. Pass through the convolutional layers
        x = self.conv1(x_permuted)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.conv2(x) # Shape: (B, num_classes, H, W)
        
        # 4. Apply global pooling to get final logits
        # Global Max Pooling is often effective for multi-label tasks as it
        # captures the strongest signal for each class across the map.
        logits = F.adaptive_max_pool2d(x, (1, 1)) # Shape: (B, num_classes, 1, 1)
        
        # Flatten to get the final (B, num_classes) shape
        logits = torch.flatten(logits, 1)
        
        return logits




