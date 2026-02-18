import torch
import torch.nn as nn
import torch.nn.functional as F


class _FreqUpBase(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        y = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        return self.proj(y)


class freup_Areadinterpolation(_FreqUpBase):
    pass


class freup_AreadinterpolationV2(_FreqUpBase):
    pass


class freup_Cornerdinterpolation(_FreqUpBase):
    pass


class freup_Periodicpadding(_FreqUpBase):
    pass