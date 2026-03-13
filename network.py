"""
network.py  –  Exercise 5: CNN Architecture
============================================
Implements:
  (d) 3 × (Conv2d + MaxPool2d) building blocks
  (e) 3 Fully-Connected (Linear) layers
  (f) Forward pass with ReLU activations
  (g) Flatten before FC layers
  (h) Cross-entropy loss as the final step in forward()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """
    Small CNN for 3-class image classification (person / rider / car).

    Architecture (input: 3 × 64 × 64):
    ┌───────────────────────────────────────────────────────────┐
    │  Conv1  5×5 s=1  → 24 filters  → ReLU → MaxPool 3×3 s=2  │
    │  Conv2  5×5 s=1  → 32 filters  → ReLU → MaxPool 3×3 s=2  │
    │  Conv3  5×5 s=1  → 50 filters  → ReLU → MaxPool 3×3 s=2  │
    ├───────────────────────────────────────────────────────────┤
    │  Flatten  (50 × 3 × 3 = 450 units)                        │
    │  FC1 450 → 100  ReLU                                      │
    │  FC2 100 →  50  ReLU                                      │
    │  FC3  50 →   3  (logits)                                  │
    └───────────────────────────────────────────────────────────┘

    Spatial size trace (no padding, all convolutions):
      input  :   3 × 64 × 64
      conv1  :  24 × 60 × 60    (floor((64-5)/1)+1 = 60)
      pool1  :  24 × 29 × 29    (floor((60-3)/2)+1 = 29)
      conv2  :  32 × 25 × 25    (floor((29-5)/1)+1 = 25)
      pool2  :  32 × 12 × 12    (floor((25-3)/2)+1 = 12)
      conv3  :  50 ×  8 ×  8    (floor((12-5)/1)+1 =  8)
      pool3  :  50 ×  3 ×  3    (floor(( 8-3)/2)+1 =  3)
      flatten:  450
    """

    def __init__(self, num_categories: int = 3):
        super().__init__()

        # ── (d) Convolution layers ──────────────────────────────────────
        # Each Conv2d: receptive field 5×5, stride 1, no padding
        self.conv1 = nn.Conv2d(in_channels=3,  out_channels=24, kernel_size=5, stride=1)
        self.conv2 = nn.Conv2d(in_channels=24, out_channels=32, kernel_size=5, stride=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=50, kernel_size=5, stride=1)

        # ── (d) Pooling layers ─────────────────────────────────────────
        # Shared MaxPool2d: 3×3 window, stride 2  (reduces spatial dims)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2)

        # ── (e) Fully-connected layers ─────────────────────────────────
        # Input to fc1 = 50 × 3 × 3 = 450  (see size trace above)
        self.fc1 = nn.Linear(450, 100)
        self.fc2 = nn.Linear(100, 50)
        self.fc3 = nn.Linear(50, num_categories)

    # ── (f, g, h) Forward pass ─────────────────────────────────────────
    def forward(self, x: torch.Tensor, labels: torch.Tensor = None):
        """
        Args:
            x      : FloatTensor of shape (N, 3, 64, 64)
            labels : LongTensor  of shape (N,)  — pass None at inference time

        Returns:
            loss   : scalar Tensor (cross-entropy) if labels given, else None
            logits : FloatTensor of shape (N, num_categories)
        """

        # ── (f) Conv block 1: Conv → ReLU → MaxPool ────────────────────
        x = self.pool(F.relu(self.conv1(x)))   # → 24 × 29 × 29

        # ── (f) Conv block 2: Conv → ReLU → MaxPool ────────────────────
        x = self.pool(F.relu(self.conv2(x)))   # → 32 × 12 × 12

        # ── (f) Conv block 3: Conv → ReLU → MaxPool ────────────────────
        x = self.pool(F.relu(self.conv3(x)))   # → 50 ×  3 ×  3

        # ── (g) Flatten ─────────────────────────────────────────────────
        # The conv output is 3-D (C × H × W); Linear layers need 1-D vectors.
        # x.size(0) preserves the batch dimension.
        x = x.view(x.size(0), -1)              # → 450

        # ── (g) Fully-connected layers with ReLU ───────────────────────
        x = F.relu(self.fc1(x))                # → 100
        x = F.relu(self.fc2(x))                # →  50
        logits = self.fc3(x)                   # →   3  (raw scores / logits)

        # ── (h) Cross-entropy loss ──────────────────────────────────────
        # F.cross_entropy applies log-softmax internally, so the last
        # Linear layer must output raw logits (no Softmax before this).
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return loss, logits
