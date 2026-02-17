import torch
import torch.nn as nn

from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class LoRAConv2d(nn.Module):
    """LoRA wrapper for Conv2d layers."""

    def __init__(self, conv, rank=8, alpha=1.0, dropout=0.0):
        super().__init__()
        if not isinstance(conv, nn.Conv2d):
            raise TypeError('LoRAConv2d expects a nn.Conv2d base layer.')
        if conv.groups != 1:
            raise ValueError('LoRAConv2d currently supports only groups=1 Conv2d.')
        if rank <= 0:
            raise ValueError(f'rank must be > 0, got {rank}')

        self.base_conv = conv
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.runtime_scale = 1.0
        self.dropout = nn.Dropout2d(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        self.merged = False

        for p in self.base_conv.parameters():
            p.requires_grad = False

        self.lora_down = nn.Conv2d(
            in_channels=conv.in_channels,
            out_channels=self.rank,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        self.lora_up = nn.Conv2d(
            in_channels=self.rank,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=1,
            bias=False
        )
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5**0.5)
        nn.init.zeros_(self.lora_up.weight)

    def set_runtime_scale(self, scale):
        self.runtime_scale = float(scale)

    def lora_parameters(self):
        yield from self.lora_down.parameters()
        yield from self.lora_up.parameters()

    def _delta_weight(self):
        # base conv equivalence:
        # up(conv_kxk) * down(conv_1x1) -> fused conv_kxk
        down_w = self.lora_down.weight[:, :, 0, 0]  # [r, in]
        up_w = self.lora_up.weight  # [out, r, k, k]
        delta = torch.einsum('orxy,ri->oixy', up_w, down_w)
        return delta * (self.scale * self.runtime_scale)

    @torch.no_grad()
    def merge(self):
        if self.merged:
            return
        self.base_conv.weight.data.add_(self._delta_weight().to(self.base_conv.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if not self.merged:
            return
        self.base_conv.weight.data.sub_(self._delta_weight().to(self.base_conv.weight.dtype))
        self.merged = False

    def forward(self, x):
        out = self.base_conv(x)
        if not self.merged:
            lora_out = self.lora_up(self.lora_down(self.dropout(x)))
            out = out + lora_out * (self.scale * self.runtime_scale)
        return out
