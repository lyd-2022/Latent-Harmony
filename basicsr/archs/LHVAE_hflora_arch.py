from copy import deepcopy

import torch
import torch.nn as nn

from basicsr.archs.lora_arch import LoRAConv2d
from basicsr.utils.registry import ARCH_REGISTRY


def _set_module(root, module_name, new_module):
    parts = module_name.split('.')
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


@ARCH_REGISTRY.register()
class RAVAEHFLora(nn.Module):
    """Frozen RAVAE backbone + LoRA adapters for encoder/decoder."""

    def __init__(
        self,
        vae_config,
        pretrain_vae_path=None,
        pretrain_param_key='params',
        rank=8,
        alpha=1.0,
        dropout=0.0,
        target_min_kernel=3
    ):
        super().__init__()
        if not isinstance(vae_config, dict):
            raise TypeError('vae_config must be a dict.')

        cfg = deepcopy(vae_config)
        arch_type = cfg.pop('type')
        self.vae = ARCH_REGISTRY.get(arch_type)(**cfg)
        self.alpha = float(alpha)
        self.target_min_kernel = int(target_min_kernel)

        if pretrain_vae_path:
            ckpt = torch.load(pretrain_vae_path, map_location='cpu')
            if pretrain_param_key is not None:
                if pretrain_param_key in ckpt:
                    ckpt = ckpt[pretrain_param_key]
                elif 'params' in ckpt:
                    ckpt = ckpt['params']
            self.vae.load_state_dict(ckpt, strict=False)

        # Freeze backbone first; only LoRA layers are trainable.
        for p in self.vae.parameters():
            p.requires_grad = False

        self.enc_lora_layers = nn.ModuleList()
        self.dec_lora_layers = nn.ModuleList()
        self._inject_lora(rank=int(rank), alpha=float(alpha), dropout=float(dropout))
        self.set_alpha(self.alpha)

    def _inject_lora(self, rank, alpha, dropout):
        replacements = []
        for name, module in self.vae.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue
            k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
            if k < self.target_min_kernel:
                continue
            if module.groups != 1:
                continue
            if name.startswith('encoder.'):
                replacements.append((name, module, 'enc'))
            elif name.startswith('decoder.'):
                replacements.append((name, module, 'dec'))

        for name, module, group in replacements:
            lora = LoRAConv2d(module, rank=rank, alpha=alpha, dropout=dropout)
            _set_module(self.vae, name, lora)
            if group == 'enc':
                self.enc_lora_layers.append(lora)
            else:
                self.dec_lora_layers.append(lora)

    def set_alpha(self, alpha):
        alpha = float(max(0.0, min(1.0, alpha)))
        self.alpha = alpha
        enc_scale = alpha
        dec_scale = 1.0 - alpha
        for layer in self.enc_lora_layers:
            layer.set_runtime_scale(enc_scale)
        for layer in self.dec_lora_layers:
            layer.set_runtime_scale(dec_scale)

    def get_lora_params(self, group='all'):
        if group == 'enc':
            layers = self.enc_lora_layers
        elif group == 'dec':
            layers = self.dec_lora_layers
        elif group == 'all':
            layers = list(self.enc_lora_layers) + list(self.dec_lora_layers)
        else:
            raise ValueError(f'Unknown LoRA group: {group}')

        params = []
        for layer in layers:
            params.extend(list(layer.lora_parameters()))
        return params

    def set_trainable_group(self, train_enc, train_dec):
        for layer in self.enc_lora_layers:
            for p in layer.lora_parameters():
                p.requires_grad = bool(train_enc)
        for layer in self.dec_lora_layers:
            for p in layer.lora_parameters():
                p.requires_grad = bool(train_dec)

    def encode(self, x, sample_posterior=True):
        return self.vae.encode(x, sample_posterior)

    def decode(self, z):
        return self.vae.decode(z)

    def forward(self, x, alpha=None):
        if alpha is not None:
            self.set_alpha(alpha)

        out = self.vae(x)
        if isinstance(out, (list, tuple)):
            if len(out) >= 3:
                return out[0], out[1], out[2]
            if len(out) == 2:
                z, posterior = self.vae.encode(x, self.vae.sample_posterior)
                return out[0], out[1], z
        raise RuntimeError('Unexpected output format from wrapped VAE.')
