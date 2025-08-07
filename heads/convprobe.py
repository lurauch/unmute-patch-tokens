import torch 
import torch.nn as nn 
import torch.nn.functional as F 

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvProbe(nn.Module):
    """
    A lightweight convolutional probe for pre-computed, 2D feature maps.

    This probe is designed to operate directly on feature maps that are already
    in a (Batch, Channels, Height, Width) format, as provided by the dataloader.

    Args:
        embed_dim (int): The number of input channels (the embedding dimension, D).
        num_classes (int): The number of output classes.
        hidden_dim (int, optional): The number of channels in the hidden conv layer. 
                                    Defaults to a reasonable fraction of embed_dim.
        drop_rate (float, optional): Dropout rate. Defaults to 0.0.
    """
    def __init__(self, embed_dim, num_classes, hidden_dim=None, drop_rate=0.0):
        super(ConvProbe, self).__init__()
        
        # If hidden_dim is not specified, let's choose a sensible default.
        # Making it smaller than embed_dim can improve efficiency.
        if hidden_dim is None:
            hidden_dim = embed_dim // 2

        # First convolutional layer to learn/aggregate local spatial patterns.
        # A 3x3 kernel with padding=1 is a standard choice to maintain resolution.
        self.conv1 = nn.Conv2d(
            in_channels=embed_dim, 
            out_channels=hidden_dim, 
            kernel_size=3, 
            padding=1
        )
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(drop_rate)
        
        # This 1x1 convolution acts as an efficient per-pixel classifier, 
        # mapping the feature channels directly to class logits for each location.
        self.conv2 = nn.Conv2d(
            in_channels=hidden_dim, 
            out_channels=num_classes, 
            kernel_size=1
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input feature map tensor of shape 
                              (batch_size, embed_dim, height, width).

        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes).
        """
        # The input 'x' is already in the correct (B, D, H, W) format.
        # No reshaping or slicing is needed.
        
        # 1. Pass through the first convolutional block
        x = self.conv1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # 2. Pass through the second (classifier) convolution
        x = self.conv2(x) # Shape is now (B, num_classes, H, W)
        
        # 3. Apply global pooling to get the final logits for each class.
        # Global Max Pooling is often a strong choice for multi-label tasks as it
        # identifies the presence of a feature anywhere in the map.
        logits = F.adaptive_max_pool2d(x, (1, 1)) # Shape: (B, num_classes, 1, 1)
        
        # Flatten the output to get the final (B, num_classes) shape for the loss function
        logits = torch.flatten(logits, 1)
        
        return logits