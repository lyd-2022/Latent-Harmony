import functools
import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np
import time
import sys
sys.path.append("/code/UHD-allinone")
from basicsr.utils.registry import ARCH_REGISTRY


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        # Adding shortcut connection
        shortcut = self.shortcut(x) if self.shortcut is not None else x
        out += shortcut
        out = self.relu(out)
        return out



@ARCH_REGISTRY.register()
class Classifier2(nn.Module):
    def __init__(self, class_num):
        super(Classifier2, self).__init__()
        self.lastOut = nn.Linear(32, class_num)

        # Condtion network with Residual Blocks
        self.CondNet = nn.Sequential(
            ResidualBlock(3, 128),
            ResidualBlock(128, 128),
            ResidualBlock(128, 128),
            nn.Conv2d(128, 32, kernel_size=1)
        )

    def forward(self, x):
        out = self.CondNet(x)
        out = nn.AdaptiveAvgPool2d(1)(out)
        out = out.view(out.size(0), -1)
        out = self.lastOut(out)
        out = F.softmax(out, dim=1)  
        return out
    
if __name__ == "__main__":
    # Test the Classifier2 model
    model = Classifier2(10)
    x = torch.randn(1, 3, 32, 32)
    output = model(x)
    print(output.size())