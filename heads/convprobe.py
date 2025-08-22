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

    """
    def __init__(self, embed_dim, num_classes, hidden_dim=None, drop_rate=0.0):
        super(ConvProbe, self).__init__()
        
        if hidden_dim is None:
            hidden_dim = embed_dim // 2

        # first convolutional layer to learn/aggregate local spatial patterns
        # a 3x3 kernel with padding=1 
        self.conv1 = nn.Conv2d(
            in_channels=embed_dim, 
            out_channels=hidden_dim, 
            kernel_size=3, 
            padding=1
        )
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(drop_rate)
        
        # 1x1 convolution as an efficient per-pixel classifier, 
        # mapping the feature channels directly to class logits for each location.
        self.conv2 = nn.Conv2d(
            in_channels=hidden_dim, 
            out_channels=num_classes, 
            kernel_size=1
        )

    def forward(self, x):
        # input (B, D, H, W) format.        
        # 1. Pass through the first convolutional block
        x = self.conv1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # pass through the second (classifier) convolution
        x = self.conv2(x) # Shape is now (B, num_classes, H, W)
        
        # pooling to get the final logits for each class
        logits = F.adaptive_max_pool2d(x, (1, 1)) # Shape: (B, num_classes, 1, 1)
        
        # flatten the output to get the final (B, num_classes) shape for the loss function
        logits = torch.flatten(logits, 1)
        
        return logits