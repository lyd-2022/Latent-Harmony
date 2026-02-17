from collections import OrderedDict
from os import path as osp
from tqdm import tqdm
import math

import torch
import torch.nn.functional as F
import torchvision.utils as tvu

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.utils import get_root_logger, imwrite, tensor2img, img2tensor
from basicsr.utils.diffjpeg import DiffJPEG
from basicsr.utils.registry import MODEL_REGISTRY
from .sr_model import SRModel


def _as_odd_kernel(v):
    v = max(1, int(v))
    return v if v % 2 == 1 else v + 1


@MODEL_REGISTRY.register()
class EQVAEModel(SRModel):
    """Stage-1 LH-VAE trainer with PDPS + LInv + LEqv."""

    def init_training_settings(self):
        train_opt = self.opt['train']
        self.net_g.train()

        # EMA
        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            for param in self.net_g_ema.parameters():
                param.data = param.data.contiguous()

            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path, self.opt['path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema(0)
            self.net_g_ema.eval()

        # Base losses
        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if train_opt.get('kl_opt'):
            self.cri_kl = build_loss(train_opt['kl_opt']).to(self.device)
        else:
            self.cri_kl = None

        # Stage-1 options
        stage1_opt = train_opt.get('stage1_loss', {})
        self.lambda_kl = float(stage1_opt.get('lambda_kl', 1.0))
        self.lambda_inv = float(stage1_opt.get('lambda_inv', 0.1))
        self.lambda_eqv = float(stage1_opt.get('lambda_eqv', 0.1))

        eqv_opt = train_opt.get('eqv', {})
        self.eqv_scale_factor = float(eqv_opt.get('scale_factor', 0.5))

        # PDPS options
        self.pdps_opt = train_opt.get('pdps', {})
        self.pdps_p0 = float(self.pdps_opt.get('p0', 0.2))
        self.pdps_p1 = float(self.pdps_opt.get('p1', 0.4))
        self.pdps_p2 = float(self.pdps_opt.get('p2', 0.4))
        p_sum = max(self.pdps_p0 + self.pdps_p1 + self.pdps_p2, 1e-8)
        self.pdps_p0 /= p_sum
        self.pdps_p1 /= p_sum
        self.pdps_p2 /= p_sum
        self.pdps_noise_max = float(self.pdps_opt.get('noise_std_max', 25.0 / 255.0))
        self.pdps_blur_sigma_max = float(self.pdps_opt.get('blur_sigma_max', 2.0))
        self.pdps_blur_kernel_max = int(self.pdps_opt.get('blur_kernel_max', 9))
        self.pdps_jpeg_q_min = float(self.pdps_opt.get('jpeg_q_min', 30.0))
        self.pdps_jpeg_q_max = float(self.pdps_opt.get('jpeg_q_max', 95.0))
        self.pdps_use_jpeg = bool(self.pdps_opt.get('use_jpeg', True))
        self.pdps_use_blur = bool(self.pdps_opt.get('use_blur', True))
        self.pdps_use_noise = bool(self.pdps_opt.get('use_noise', True))
        self.pdps_jpeger = DiffJPEG(differentiable=False).to(self.device) if self.pdps_use_jpeg else None

        # DINOv2 options
        self.inv_projector = None
        dino_opt = train_opt.get('dino', {})
        self.use_dino_inv = self.lambda_inv > 0
        self.dino_model = None
        self.dino_feat_dim = int(dino_opt.get('feat_dim', 384))
        self.dino_model_name = dino_opt.get('model_name', 'dinov2_vits14')
        self.dino_local_weight_path = dino_opt.get('local_weight_path', '')
        self.dino_image_size = int(dino_opt.get('image_size', 518))
        self.dino_patch_size = int(dino_opt.get('patch_size', 14))
        dino_mean = dino_opt.get('mean', [0.485, 0.456, 0.406])
        dino_std = dino_opt.get('std', [0.229, 0.224, 0.225])
        self.dino_mean = torch.tensor(dino_mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.dino_std = torch.tensor(dino_std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        if self.use_dino_inv:
            self._init_dino_backbone()

        self.net_d_iters = train_opt.get('net_d_iters', 1)
        self.net_d_init_iters = train_opt.get('net_d_init_iters', 0)

        self.setup_optimizers()
        self.setup_schedulers()

    def _init_dino_backbone(self):
        if not self.dino_local_weight_path:
            raise ValueError('Stage-1 LInv enabled but train.dino.local_weight_path is empty.')

        logger = get_root_logger()
        dino_model = torch.hub.load('facebookresearch/dinov2', self.dino_model_name, pretrained=False)
        state = torch.load(self.dino_local_weight_path, map_location='cpu')
        if isinstance(state, dict):
            if 'state_dict' in state:
                state = state['state_dict']
            elif 'model' in state:
                state = state['model']
        missing, unexpected = dino_model.load_state_dict(state, strict=False)
        logger.info(
            f'Loaded DINOv2 [{self.dino_model_name}] from {self.dino_local_weight_path}. '
            f'Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}'
        )
        dino_model.eval()
        for p in dino_model.parameters():
            p.requires_grad = False
        self.dino_model = dino_model.to(self.device)

        if hasattr(self.dino_model, 'patch_embed') and hasattr(self.dino_model.patch_embed, 'patch_size'):
            ps = self.dino_model.patch_embed.patch_size
            self.dino_patch_size = int(ps if isinstance(ps, int) else ps[0])

        feat_dim_map = {
            'dinov2_vits14': 384,
            'dinov2_vitb14': 768,
            'dinov2_vitl14': 1024,
            'dinov2_vitg14': 1536
        }
        self.dino_feat_dim = feat_dim_map.get(self.dino_model_name, self.dino_feat_dim)

    def _ensure_inv_projector(self, in_ch, out_ch):
        if in_ch == out_ch:
            return None
        if self.inv_projector is not None:
            if self.inv_projector.in_channels == in_ch and self.inv_projector.out_channels == out_ch:
                return self.inv_projector
        self.inv_projector = torch.nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0).to(self.device)
        if hasattr(self, 'optimizer_g'):
            self.optimizer_g.add_param_group({'params': self.inv_projector.parameters()})
        return self.inv_projector

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_type = train_opt['optim_g'].pop('type')
        optim_class = getattr(torch.optim, optim_type)
        optim_params = list(self.net_g.parameters())
        if self.inv_projector is not None:
            optim_params += list(self.inv_projector.parameters())
        self.optimizer_g = optim_class(optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

    def feed_data(self, data):
        # Fixed semantic mapping:
        # lq = real degraded input, gt = clean target
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)
        self.pdps_input = None

    def _gaussian_blur(self, x, sigma, kernel_size):
        kernel_size = _as_odd_kernel(kernel_size)
        if sigma <= 1e-8:
            return x
        half = kernel_size // 2
        coords = torch.arange(-half, half + 1, device=x.device, dtype=x.dtype)
        g = torch.exp(-(coords**2) / (2 * sigma * sigma))
        g = g / g.sum()
        kernel2d = torch.outer(g, g)
        kernel = kernel2d.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.repeat(x.shape[1], 1, 1, 1)
        return F.conv2d(x, kernel, padding=half, groups=x.shape[1])

    def _apply_synth_deg(self, clean, t):
        out = clean
        sev = max(0.0, min(1.0, float(t)))

        if self.pdps_use_blur:
            sigma = self.pdps_blur_sigma_max * sev
            ksize = max(3, _as_odd_kernel(round(3 + (self.pdps_blur_kernel_max - 3) * sev)))
            out = self._gaussian_blur(out, sigma=sigma, kernel_size=ksize)

        if self.pdps_use_noise:
            noise_std = self.pdps_noise_max * sev
            if noise_std > 0:
                out = out + torch.randn_like(out) * noise_std

        if self.pdps_use_jpeg and self.pdps_jpeger is not None:
            q = self.pdps_jpeg_q_max - (self.pdps_jpeg_q_max - self.pdps_jpeg_q_min) * sev
            out = self.pdps_jpeger(out.clamp(0, 1), quality=q)

        return out.clamp(0, 1)

    def _build_pdps_input(self, current_iter):
        total_iter = max(int(self.opt['train'].get('total_iter', 1)), 1)
        t = min(float(current_iter) / float(total_iter), 1.0)

        beta = t
        rand = torch.rand(self.lq.shape[0], 1, 1, 1, device=self.device)
        m0 = (rand < self.pdps_p0).float()
        m1 = ((rand >= self.pdps_p0) & (rand < self.pdps_p0 + self.pdps_p1)).float()
        m2 = 1.0 - m0 - m1

        synth = self._apply_synth_deg(self.gt, t)
        mixed = (1.0 - beta) * self.gt + beta * self.lq
        pdps_input = m0 * self.gt + m1 * synth + m2 * mixed
        pdps_input = pdps_input.clamp(0, 1)

        branch_ids = torch.zeros_like(rand)
        branch_ids = branch_ids + m1 * 1.0 + m2 * 2.0
        branch_scalar = branch_ids.mean()
        return pdps_input, t, branch_scalar

    @torch.no_grad()
    def _extract_dino_patch_tokens(self, clean_img):
        if self.dino_image_size > 0:
            clean_img = F.interpolate(
                clean_img, size=(self.dino_image_size, self.dino_image_size), mode='bilinear', align_corners=False
            )
        clean_img = (clean_img - self.dino_mean) / self.dino_std

        if hasattr(self.dino_model, 'forward_features'):
            feat = self.dino_model.forward_features(clean_img)
            if isinstance(feat, dict):
                if 'x_norm_patchtokens' in feat:
                    tokens = feat['x_norm_patchtokens']
                elif 'x_prenorm' in feat:
                    tokens = feat['x_prenorm']
                else:
                    tokens = next(iter(feat.values()))
            else:
                tokens = feat
        else:
            tokens = self.dino_model(clean_img)

        if tokens.dim() == 4:
            return tokens
        if tokens.dim() == 2:
            return tokens[:, :, None, None]
        if tokens.dim() != 3:
            raise RuntimeError(f'Unexpected DINO token shape: {tuple(tokens.shape)}')

        b, n, c = tokens.shape
        hw = int(round(math.sqrt(n)))
        if hw * hw != n:
            # likely includes CLS token
            n_wo_cls = n - 1
            hw = int(round(math.sqrt(n_wo_cls)))
            if hw * hw == n_wo_cls:
                tokens = tokens[:, 1:, :]
                n = n_wo_cls
            else:
                raise RuntimeError(f'Cannot reshape DINO tokens of length {n} into a patch grid.')

        feat_map = tokens.transpose(1, 2).reshape(b, c, hw, hw).contiguous()
        return feat_map

    def _compute_inv_loss(self, z):
        if not self.use_dino_inv or self.dino_model is None or self.lambda_inv <= 0:
            return z.new_zeros(())

        with torch.no_grad():
            dino_feat = self._extract_dino_patch_tokens(self.gt)

        z_aligned = F.interpolate(z, size=dino_feat.shape[2:], mode='bilinear', align_corners=False)
        proj = self._ensure_inv_projector(z_aligned.shape[1], dino_feat.shape[1])
        if proj is not None:
            z_aligned = proj(z_aligned)
        return F.l1_loss(z_aligned, dino_feat)

    def _compute_eqv_loss(self, z):
        if self.lambda_eqv <= 0:
            return z.new_zeros(())
        if self.eqv_scale_factor <= 0 or self.eqv_scale_factor >= 1:
            raise ValueError(f'eqv.scale_factor must be in (0, 1), got {self.eqv_scale_factor}')

        z_down = F.interpolate(z, scale_factor=self.eqv_scale_factor, mode='bilinear', align_corners=False)
        net_g = self.get_bare_model(self.net_g)
        pred_down = net_g.decode(z_down)
        gt_down = F.interpolate(self.gt, size=pred_down.shape[2:], mode='bilinear', align_corners=False)
        return F.l1_loss(pred_down, gt_down)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        self.pdps_input, t_value, pdps_branch = self._build_pdps_input(current_iter)
        raw_out = self.net_g(self.pdps_input)

        if isinstance(raw_out, (list, tuple)):
            recon = raw_out[0]
            posterior = raw_out[1] if len(raw_out) > 1 else None
            z = raw_out[2] if len(raw_out) > 2 else None
        else:
            recon = raw_out
            posterior = None
            z = None

        if z is None:
            net_g = self.get_bare_model(self.net_g)
            if not hasattr(net_g, 'encode'):
                raise RuntimeError('Network output does not contain latent z and encode() is not available.')
            z, posterior_fallback = net_g.encode(self.pdps_input, net_g.sample_posterior)
            if posterior is None:
                posterior = posterior_fallback

        l_recon = self.cri_pix(recon, self.gt) if self.cri_pix else F.l1_loss(recon, self.gt)

        if posterior is None:
            raise RuntimeError('Posterior is required for KL loss in Stage-1.')
        if self.cri_kl:
            l_kl_raw = self.cri_kl(posterior)
        else:
            kl = posterior.kl()
            l_kl_raw = torch.sum(kl) / kl.shape[0]

        l_vae = l_recon + self.lambda_kl * l_kl_raw
        l_inv_raw = self._compute_inv_loss(z)
        l_eqv_raw = self._compute_eqv_loss(z)
        l_inv = self.lambda_inv * l_inv_raw
        l_eqv = self.lambda_eqv * l_eqv_raw
        l_total = l_vae + l_inv + l_eqv

        l_total.backward()
        self.optimizer_g.step()

        # keep tuple-like structure used by visualization paths
        self.output = (recon, posterior, z)

        loss_dict = OrderedDict()
        loss_dict['l_stage1_total'] = l_total
        loss_dict['l_vae'] = l_vae
        loss_dict['l_recon'] = l_recon
        loss_dict['l_kl'] = l_kl_raw
        loss_dict['l_inv'] = l_inv_raw
        loss_dict['l_eqv'] = l_eqv_raw
        loss_dict['pdps_branch'] = pdps_branch
        loss_dict['t'] = recon.new_tensor(float(t_value))
        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        self.net_g.eval()
        net_g = self.get_bare_model(self.net_g)
        with torch.no_grad():
            raw_out = net_g(self.lq)
        self.output = raw_out
        self.net_g.train()

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        logger = get_root_logger()
        logger.info('Only support single GPU validation.')
        self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}

        pbar = tqdm(total=len(dataloader), unit='image')

        if with_metrics:
            if not hasattr(self, 'metric_results'):
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            self._initialize_best_metric_results(dataset_name)
            self.metric_results = {metric: 0 for metric in self.metric_results}
            self.key_metric = self.opt['val'].get('key_metric')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)
            self.test()

            sr_img = tensor2img(self.output[0] if isinstance(self.output, (list, tuple)) else self.output)
            metric_data = [img2tensor(sr_img).unsqueeze(0) / 255, self.gt]

            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                if self.opt['is_train']:
                    save_img_path = osp.join(
                        self.opt['path']['visualization'], 'image_results', f'{current_iter}', f'{img_name}.png'
                    )
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name, f'{img_name}_{self.opt["val"]["suffix"]}.png'
                        )
                    else:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name, f'{img_name}_{self.opt["name"]}.png'
                        )
                imwrite(sr_img, save_img_path)

            if with_metrics:
                for name, _ in self.opt['val']['metrics'].items():
                    tmp_result = self.metric_funcs[name](*metric_data)
                    self.metric_results[name] += tmp_result.item()

            pbar.update(1)
            pbar.set_description(f'Test {img_name}')

        pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)

            if self.key_metric is not None:
                to_update = self._update_best_metric_result(
                    dataset_name, self.key_metric, self.metric_results[self.key_metric], current_iter
                )
                if to_update:
                    self.save_network(self.net_g, 'net_g_best', current_iter)
            else:
                updated = []
                for name, _ in self.opt['val']['metrics'].items():
                    tmp_updated = self._update_best_metric_result(
                        dataset_name, name, self.metric_results[name], current_iter
                    )
                    updated.append(tmp_updated)
                if sum(updated):
                    self.save_network(self.net_g, 'net_g_best', current_iter)

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        log_str = f'Validation {dataset_name}\n'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
            if hasattr(self, 'best_metric_results'):
                log_str += (
                    f'\tBest: {self.best_metric_results[dataset_name][metric]["val"]:.4f} @ '
                    f'{self.best_metric_results[dataset_name][metric]["iter"]} iter'
                )
            log_str += '\n'

        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{dataset_name}/{metric}', value, current_iter)

    def vis_single_code(self, up_factor=2):
        net_g = self.get_bare_model(self.net_g)
        codenum = self.opt['network_g']['codebook_params'][0][1]
        with torch.no_grad():
            code_idx = torch.arange(codenum).reshape(codenum, 1, 1, 1)
            code_idx = code_idx.repeat(1, 1, up_factor, up_factor)
            output_img = net_g.decode_indices(code_idx)
            output_img = tvu.make_grid(output_img, nrow=32)
        return output_img.unsqueeze(0)

    def get_current_visuals(self):
        vis_samples = 16
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()[:vis_samples]
        result = self.output[0] if isinstance(self.output, (list, tuple)) else self.output
        out_dict['result'] = result.detach().cpu()[:vis_samples]
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()[:vis_samples]
        return out_dict

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
