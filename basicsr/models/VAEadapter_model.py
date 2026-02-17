from collections import OrderedDict
from copy import deepcopy
from os import path as osp
from tqdm import tqdm

import torch
import torchvision.utils as tvu
import pyiqa

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.utils import get_root_logger, imwrite, tensor2img, img2tensor
from basicsr.utils.hf_ops import extract_hf_fft
from basicsr.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel


@MODEL_REGISTRY.register()
class VAEadapter(BaseModel):
    """Stage-2 trainer for HF-LoRA alternating optimization."""

    def __init__(self, opt):
        super().__init__(opt)

        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        if self.opt['val'].get('metrics') is not None:
            self.metric_funcs = {}
            for _, metric_opt in self.opt['val']['metrics'].items():
                mopt = metric_opt.copy()
                name = mopt.pop('type', None)
                mopt.pop('better', None)
                self.metric_funcs[name] = pyiqa.create_metric(name, device=self.device, **mopt)

        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            strict = self.opt['path'].get('strict_load_g', True)
            self.load_network(self.net_g, load_path, strict)

        if self.is_train:
            self.init_training_settings()

        self.net_g_best = deepcopy(self.net_g)

    def init_training_settings(self):
        train_opt = self.opt['train']
        self.net_g.train()

        stage2_opt = train_opt.get('stage2_loss', {})
        self.lambda_hf_fid = float(stage2_opt.get('lambda_hf_fid', 1.0))
        self.lambda_gan = float(stage2_opt.get('lambda_gan', 0.1))
        self.alpha = float(train_opt.get('alpha', 0.5))
        self.alternate_period = max(1, int(train_opt.get('alternate_period', 1)))

        hf_opt = train_opt.get('hf', {})
        self.hf_cutoff_ratio = float(hf_opt.get('cutoff_ratio', 0.15))

        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = build_loss({'type': 'L1Loss', 'loss_weight': 1.0, 'reduction': 'mean'}).to(self.device)

        if train_opt.get('gan_opt'):
            self.cri_gan = build_loss(train_opt['gan_opt']).to(self.device)
        else:
            self.cri_gan = None

        self.net_d_hf = None
        if self.lambda_gan > 0:
            disc_opt = self.opt.get('network_d_hf', train_opt.get('network_d_hf', None))
            if disc_opt is None:
                raise ValueError('GAN branch enabled but network_d_hf is not configured.')
            self.net_d_hf = build_network(disc_opt)
            self.net_d_hf = self.model_to_device(self.net_d_hf)
            self.net_d_hf.train()

            load_d = self.opt['path'].get('pretrain_network_d_hf', None)
            if load_d is not None:
                strict_d = self.opt['path'].get('strict_load_d', True)
                self.load_network(self.net_d_hf, load_d, strict_d)

        self.setup_optimizers()
        self.setup_schedulers()

    def _build_optimizer(self, optim_cfg, params):
        cfg = deepcopy(optim_cfg)
        optim_type = cfg.pop('type')
        return self.get_optimizer(optim_type, params, **cfg)

    def setup_optimizers(self):
        train_opt = self.opt['train']
        bare_g = self.get_bare_model(self.net_g)
        if not hasattr(bare_g, 'get_lora_params'):
            raise RuntimeError('network_g must implement get_lora_params(group) for Stage-2 training.')

        enc_params = bare_g.get_lora_params('enc')
        dec_params = bare_g.get_lora_params('dec')
        if len(enc_params) == 0 or len(dec_params) == 0:
            raise RuntimeError('No LoRA params found in encoder/decoder groups.')

        enc_opt = train_opt.get('optim_enc', train_opt['optim_g'])
        dec_opt = train_opt.get('optim_dec', train_opt['optim_g'])
        self.optimizer_enc = self._build_optimizer(enc_opt, enc_params)
        self.optimizer_dec = self._build_optimizer(dec_opt, dec_params)
        self.optimizers.extend([self.optimizer_enc, self.optimizer_dec])

        self.optimizer_d = None
        if self.net_d_hf is not None:
            d_params = [p for p in self.net_d_hf.parameters() if p.requires_grad]
            optim_d_cfg = train_opt.get('optim_d', train_opt['optim_g'])
            self.optimizer_d = self._build_optimizer(optim_d_cfg, d_params)
            self.optimizers.append(self.optimizer_d)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def _set_requires_grad(self, net, requires_grad):
        if net is None:
            return
        for p in net.parameters():
            p.requires_grad = requires_grad

    def _set_training_stage(self, train_enc, train_dec, train_disc):
        bare_g = self.get_bare_model(self.net_g)
        bare_g.set_trainable_group(train_enc=train_enc, train_dec=train_dec)
        self._set_requires_grad(self.net_d_hf, train_disc)

    def _forward_g(self):
        out = self.net_g(self.lq, alpha=self.alpha)
        if isinstance(out, (list, tuple)):
            if len(out) >= 3:
                return out[0], out[1], out[2]
            if len(out) == 2:
                return out[0], out[1], None
        return out, None, None

    def _hf(self, x):
        return extract_hf_fft(x, cutoff_ratio=self.hf_cutoff_ratio)

    def _is_fhf_step(self, current_iter):
        block = (current_iter - 1) // self.alternate_period
        return block % 2 == 0

    def optimize_parameters(self, current_iter):
        loss_dict = OrderedDict()
        hf_gt = self._hf(self.gt)

        if self._is_fhf_step(current_iter):
            # FHF-LoRA: update encoder LoRA only.
            self._set_training_stage(train_enc=True, train_dec=False, train_disc=False)
            self.optimizer_enc.zero_grad()

            recon, posterior, z = self._forward_g()
            hf_pred = self._hf(recon)
            l_hf_fid = self.cri_pix(hf_pred, hf_gt) * self.lambda_hf_fid
            l_hf_fid.backward()
            self.optimizer_enc.step()

            self.output = recon
            self.posterior = posterior
            self.latent = z
            loss_dict['l_hf_fid'] = l_hf_fid
            loss_dict['stage'] = recon.new_tensor(0.0)
        else:
            # PHF-LoRA: update decoder LoRA (+ HF discriminator).
            self._set_training_stage(train_enc=False, train_dec=True, train_disc=True)

            # 1) Discriminator step
            if self.net_d_hf is not None and self.optimizer_d is not None:
                self.optimizer_d.zero_grad()
                with torch.no_grad():
                    recon_det, _, _ = self._forward_g()
                    hf_fake_det = self._hf(recon_det)
                pred_real = self.net_d_hf(hf_gt)
                pred_fake = self.net_d_hf(hf_fake_det.detach())
                l_d_real = self.cri_gan(pred_real, True, is_disc=True)
                l_d_fake = self.cri_gan(pred_fake, False, is_disc=True)
                l_d_total = 0.5 * (l_d_real + l_d_fake)
                l_d_total.backward()
                self.optimizer_d.step()
                loss_dict['l_d_real'] = l_d_real
                loss_dict['l_d_fake'] = l_d_fake

            # 2) Decoder LoRA (generator) step
            self.optimizer_dec.zero_grad()
            recon, posterior, z = self._forward_g()
            hf_pred = self._hf(recon)

            l_total = recon.new_tensor(0.0)
            l_hf_fid = self.cri_pix(hf_pred, hf_gt) * self.lambda_hf_fid
            l_total = l_total + l_hf_fid
            loss_dict['l_hf_fid'] = l_hf_fid

            if self.net_d_hf is not None and self.cri_gan is not None and self.lambda_gan > 0:
                pred_fake_g = self.net_d_hf(hf_pred)
                l_hf_gan = self.cri_gan(pred_fake_g, True, is_disc=False) * self.lambda_gan
                l_total = l_total + l_hf_gan
                loss_dict['l_hf_gan'] = l_hf_gan

            l_total.backward()
            self.optimizer_dec.step()

            self.output = recon
            self.posterior = posterior
            self.latent = z
            loss_dict['stage'] = recon.new_tensor(1.0)

        self.log_dict = self.reduce_loss_dict(loss_dict)

    def test(self):
        self.net_g.eval()
        with torch.no_grad():
            recon, posterior, z = self._forward_g()
        self.output = recon
        self.posterior = posterior
        self.latent = z
        self.net_g.train()

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        logger = get_root_logger()
        logger.info('Only support single GPU validation.')
        self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img, save_as_dir=None):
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

            sr_img = tensor2img(self.output)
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
                if save_as_dir:
                    save_as_img_path = osp.join(save_as_dir, f'{img_name}.png')
                    imwrite(sr_img, save_as_img_path)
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
            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        log_str = f'Validation {dataset_name}\n'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}\n'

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
        out_dict['result'] = self.output.detach().cpu()[:vis_samples]
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()[:vis_samples]
        return out_dict

    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        if self.net_d_hf is not None:
            self.save_network(self.net_d_hf, 'net_d_hf', current_iter)
        self.save_training_state(epoch, current_iter)
