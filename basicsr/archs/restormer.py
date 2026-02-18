import torch.nn as nn


class TransformerBlock(nn.Module):
    """Lightweight spatial transformer-style block."""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=1, num_channels=dim)
        self.proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x):
        return x + self.proj(self.norm(x))