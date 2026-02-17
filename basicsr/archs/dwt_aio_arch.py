import torch
# import pytorch_lightning as pl # type: ignore
import torch.nn.functional as F
from contextlib import contextmanager
import torch.nn as nn
import sys
sys.path.append("/code/UHD-allinone")

# from taming.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer

from basicsr.archs.encoder_3 import Encoder, Decoder
from basicsr.utils.distributions.distributions import DiagonalGaussianDistribution

from basicsr.utils.vae_util import instantiate_from_config
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs.MAB import MAB
from basicsr.archs.Fourier_Upsampling import freup_Areadinterpolation,freup_AreadinterpolationV2,freup_Cornerdinterpolation,freup_Periodicpadding
from basicsr.archs.encoder_3 import nonlinearity, Normalize, ResnetBlock, Downsample, Upsample,fresadd,AttnBlock,LinAttnBlock
# from basicsr.archs.encoder import make_attn
import numpy as np
from basicsr.archs.wtconv import WTConv2d

from basicsr.archs.wtconv.util import wavelet



from basicsr.utils.modules.attention import LinearAttention
from basicsr.archs.fourmer import ProcessBlock
from basicsr.archs.restormer import TransformerBlock

from basicsr.archs.Resblock.Res_four import Res_four,Res_four2,Res_four3,Res_four4,Res_four5,Res_four6,Res_four7,Res_four8,Res_four9,Res_four10,Res_four11,Res_four12
   

from basicsr.utils.registry import ARCH_REGISTRY



class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x
    

    

def make_attn(in_channels, attn_type="vanilla"):
    assert attn_type in ["vanilla", "linear","Fourmer","restormer", "none"], f'attn_type {attn_type} unknown'
    print(f"making attention of type '{attn_type}' with {in_channels} in_channels")
    if attn_type == "vanilla":
        return AttnBlock(in_channels)
    elif attn_type == "none":
        return nn.Identity(in_channels)
    elif attn_type == "Fourmer":
        return ProcessBlock(in_channels)
    elif attn_type == "restormer":
        return TransformerBlock(in_channels,num_heads=4)
    else:
        return LinAttnBlock(in_channels)



def make_res(in_channels, out_channels,temb_channels,dropout, res_type="vanilla"):
    assert res_type in ["vanilla", "Fourmer","MAB","Res_four","Res_four2","Res_four3","Res_four4","Res_four5","Res_four6","Res_four7","Res_four8","Res_four9","Res_four10","Res_four11","Res_four12","none"], f'res_type {res_type} unknown'
    print(f"making res of type '{res_type}' with {in_channels} in_channels")
    if res_type == "vanilla":
        return ResnetBlock(in_channels=in_channels,
                                         out_channels=out_channels,
                                         temb_channels=temb_channels,
                                         dropout=dropout)
    elif res_type == "Fourmer":
        return ProcessBlock(in_channels,out_channels)
    elif res_type == "Res_four":
        return Res_four(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four2":
        return Res_four2(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four3":
        return Res_four3(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four4":
        return Res_four4(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four5":
        return Res_four5(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four6":
        return Res_four6(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four7":
        return Res_four7(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four8":
        return Res_four8(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)
    elif res_type == "Res_four9":
        return Res_four9(in_channels=in_channels,
                                         out_channels=out_channels,
                                         dropout=dropout)

    elif res_type == "Res_four10":
        return Res_four10(in_channels=in_channels,
                                            out_channels=out_channels,
                                            dropout=dropout)
    elif res_type == "Res_four11":
        return Res_four11(in_channels=in_channels,
                                            out_channels=out_channels,
                                            dropout=dropout)
    elif res_type == "Res_four12":
        return Res_four12(in_channels=in_channels,
                                            out_channels=out_channels,
                                            dropout=dropout)
    elif res_type == "MAB":
        return MAB(in_channels, out_channels)

    else:
        return nn.Identity(in_channels)
    
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
class LayerNorm2d(nn.Module):

    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)
    

class LayerNormFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps

        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)

        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(
            dim=0), None
    



class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1,
                               bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1,
                               groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True)

        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1,
                               bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma

class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None
    
    def forward(self, x):
        return torch.mul(self.weight, x)
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


# FC
class FC(nn.Module):
    def __init__(self, dim, growth_rate=2.0):
        super().__init__()
        hidden_dim = int(dim * growth_rate)

        self.fc = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 3, 1, 1),
            nn.GELU(), 
            nn.Conv2d(hidden_dim, dim, 1, 1, 0)
        )

    def forward(self, x):
        return self.fc(x)


# Local feature
class Local(nn.Module):
    def __init__(self, dim, growth_rate=2.0):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        hidden_dim = int(dim // growth_rate)

        self.weight = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, 1, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.weight(y)
        return x*y


# Gobal feature
class Gobal(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.act2 = nn.GELU()
        self.conv3 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.act3 = nn.Sigmoid()

    def forward(self, x):
        _, C, H, W = x.shape
        y = F.interpolate(x, size=[C, C], mode='bilinear', align_corners=True) #[1, 64, 64, 64]
        # b c w h -> b c h w
        y = self.act1(self.conv1(y)).permute(0, 1, 3, 2)
        # b c h w -> b w h c
        y = self.act2(self.conv2(y)).permute(0, 3, 2, 1)
        # b w h c -> b c w h
        y = self.act3(self.conv3(y)).permute(0, 3, 1, 2)
        y = F.interpolate(y, size=[H, W], mode='bilinear', align_corners=True)
        return x*y

class AttBlock(nn.Module):
    def __init__(self, dim, ffn_scale=2.0):
        super().__init__()

        self.norm1 = LayerNorm(dim) 
        self.norm2 = LayerNorm(dim) 

        self.local = Local(dim, ffn_scale)
        self.gobal = Gobal(dim)
        self.conv = nn.Conv2d(2*dim, dim, 1, 1, 0)
        # Feedforward layer
        self.fc = FC(dim, ffn_scale) 

    def forward(self, x):
        y = self.norm1(x)
        y_l = self.local(y)
        y_g = self.gobal(y)
        y = self.conv(torch.cat([y_l, y_g], dim=1)) + x

        y = self.fc(self.norm2(y)) + y
        return y

# @ARCH_REGISTRY.register()
class dwt_aio(nn.Module):
    def __init__(self, dim, n_blocks=8, dwt_levels = 3,ffn_scale=2.0, upscaling_factor=4,vae_weight=None,config=None,sample= True,dwt_dim = 16,num_heads=3,param_key = 'params',mid_dim =24):
        super().__init__()
        # out_dim = dim+16
        self.dwt_levels = dwt_levels
        with open(config) as f:
            # config = yaml.load(f, Loader=yaml.FullLoader)
            config = yaml.load(f, Loader=yaml.FullLoader)["network_g"]
            config.pop('type')
            self.vae = AutoencoderKL_dwt(**config)
            self.sample = sample
            if vae_weight:
                print(torch.load(vae_weight,map_location='cpu').keys())
                msg = self.vae.load_state_dict(torch.load(vae_weight,map_location='cpu')[param_key],strict=False)
                print(f"load vae weight from{param_key}")
                print(f"load vae weight from {vae_weight}")
                print('missing keys:',len(msg.missing_keys),'unexpected keys:',len(msg.unexpected_keys))
                
           
            a =0
            for name, param in self.vae.named_parameters():
                if name in msg.missing_keys:
                    param.requires_grad = True
                    a +=1
                    

                else:
                    param.requires_grad = False
            print(f"adapter num is {a}")
            assert len(msg.missing_keys) == a

        # self.to_feat = nn.Sequential(
        #     nn.Conv2d(3, dim // upscaling_factor, 3, 1, 1),
        #     nn.PixelUnshuffle(upscaling_factor),
        #     nn.Conv2d(dim*upscaling_factor, dim, 1, 1, 0),
        # )

        self.feats = nn.Sequential(*[AttBlock(dim, ffn_scale) for _ in range(n_blocks)])

        # self.to_img = nn.Sequential(
        #     nn.Conv2d(out_dim, dim, 3, 1, 1),
        #     nn.PixelShuffle(upscaling_factor)
        # )
        # self.merge2 =  nn.Sequential(  # 这里考虑加一个MOE
        #     nn.Conv2d(mid_dim, out_dim-dim, 3, 1, 1),
        # )
        # self.merge1 =  nn.Sequential(  # 这里考虑加一个MOE
        #     nn.Conv2d(out_dim, mid_dim, 3, 1, 1),
        # )
        self.rec_block = nn.Sequential(WTConv2d(3, 3, kernel_size=5, stride=1, bias=True, wt_levels=3, wt_type='db1'),
                                       nn.Conv2d(3, 16, 1, 1, 0),
                                       nn.Conv2d(16, 3, 1, 1, 0),
                                       WTConv2d(3, 3, kernel_size=5, stride=1, bias=True, wt_levels=3, wt_type='db1')
                                       )
    def forward_res(self, input):
        x = self.vae.encode(input,True)[0]

        

        x = self.feats(x) + x #[1, 64, 240, 135]

        
        input = input + self.rec_block(input)
        
        x = self.vae.decode(x) + input

        

        return x

    def forward(self, input):
        # x0 = self.to_feat(input)
        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []
        curr_x_ll = input
        for i in range(self.dwt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)

            curr_x = self.wt_function(curr_x_ll)
            curr_x_ll = curr_x[:,:,0,:,:]
            
            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0]* 4, shape_x[1] , shape_x[3], shape_x[4])
            
            curr_x_tag  = self.vae.encode(curr_x_tag,True)[0]
            curr_x_tag = self.feats(curr_x_tag)+curr_x_tag

            curr_x_tag = self.wavelet_scale[i](self.vae.decode(curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:,:,0,:,:])

            x_h_in_levels.append(curr_x_tag[:,:,1:4,:,:])
        
        next_x_ll = 0
        if self.dwt_levels > 0:
            del curr_x_tag,curr_x

        for i in range(self.dwt_levels-1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll

            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = self.iwt_function(curr_x)

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]
        if self.dwt_levels > 0:
            del x_ll_in_levels,x_h_in_levels,curr_x,shape_x,shapes_in_levels,curr_shape,curr_x_h,curr_x_ll
        output = self.forwarad_ref(input)
        output= next_x_ll+output
        
        return output


        


# @ARCH_REGISTRY.register()
class AutoencoderKL_dwt(nn.Module):
    def __init__(self,
                 ddconfig,    
                 embed_dim,
                 optim,
                 dwt_levels,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 sample_posterior=True,
                 ):
        super().__init__()
        self.image_key = image_key
        self.sample_posterior = sample_posterior
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.dwt_levels = int(dwt_levels)
        # self.loss = instantiate_from_config(lossconfig)
        self.learning_rate = optim["lr"]
        assert ddconfig["double_z"]
        self.quant_conv = torch.nn.Conv2d(2*ddconfig["z_channels"], 2*embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.embed_dim = embed_dim
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

        self.wt_filter, self.iwt_filter = wavelet.create_wavelet_filter('db1', 3, 3, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)
        self.wavelet_scale = nn.ModuleList(
        [_ScaleModule([1,3,1,1], init_scale=0.1) for _ in range(self.dwt_levels)]
        )
        
        self.wt_function = wavelet.wavelet_transform_init(self.wt_filter)
        self.iwt_function = wavelet.inverse_wavelet_transform_init(self.iwt_filter)

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x,sample_posterior):
        h = self.encoder(x)
        moments = self.quant_conv(h)
        posterior = DiagonalGaussianDistribution(moments)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        return z,posterior

    def decode(self, z):
        z = self.post_quant_conv(z)
        dec = self.decoder(z)
        return dec

    def forward(self, input):
        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []
        curr_x_ll = input
        for i in range(self.dwt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)

            curr_x = self.wt_function(curr_x_ll)
            curr_x_ll = curr_x[:,:,0,:,:]
            
            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0]* 4, shape_x[1] , shape_x[3], shape_x[4])
            

            curr_x_tag = self.wavelet_scale[i](self.forwarad_vae(curr_x_tag)[0])
            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:,:,0,:,:])

            x_h_in_levels.append(curr_x_tag[:,:,1:4,:,:])
        
        next_x_ll = 0
        if self.dwt_levels > 0:
            del curr_x_tag,curr_x

        for i in range(self.dwt_levels-1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll

            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = self.iwt_function(curr_x)

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]
        if self.dwt_levels > 0:
            del x_ll_in_levels,x_h_in_levels,curr_x,shape_x,shapes_in_levels,curr_shape,curr_x_h,curr_x_ll
        output,posterior = self.forwarad_vae(input)
        output= next_x_ll+output
        
        return output,posterior
    


    def forwarad_vae(self, input):
        z,posterior = self.encode(input,self.sample_posterior)
        dec = self.decode(z)
        return dec, posterior

    def get_input(self, batch, k):
        # x = batch[k]
        x = batch
        # print(x.shape)
        if len(x.shape) == 3:
            x = x[..., None]
        # x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()
        return x
        
        

        
    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.encoder.parameters())+
                                  list(self.decoder.parameters())+
                                  list(self.quant_conv.parameters())+
                                  list(self.post_quant_conv.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    @torch.no_grad()
    def log_images(self, batch, only_inputs=False, **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        if not only_inputs:
            xrec, posterior = self(x)
            if x.shape[1] > 3:
                # colorize with random projection
                assert xrec.shape[1] > 3
                x = self.to_rgb(x)
                xrec = self.to_rgb(xrec)
            log["samples"] = self.decode(torch.randn_like(posterior.sample()))
            log["reconstructions"] = xrec
        log["inputs"] = x
        return log

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x

class Decoder(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult=(1,2,4,8), num_res_blocks,
                 attn_resolutions, dropout=0.0, freup_type= None, in_channels,
                 resolution, z_channels, give_pre_end=False, tanh_out=False, use_linear_attn=False,
                 attn_type="vanilla",res_type="vanilla", **ignorekwargs):
        super().__init__()
        if use_linear_attn: attn_type = "linear"
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.give_pre_end = give_pre_end
        self.tanh_out = tanh_out

        # compute in_ch_mult, block_in and curr_res at lowest res
        in_ch_mult = (1,)+tuple(ch_mult)
        block_in = ch*ch_mult[self.num_resolutions-1]
        curr_res = resolution // 2**(self.num_resolutions-1)
        self.z_shape = (1,z_channels,curr_res,curr_res)
        print("Working with z of shape {} = {} dimensions.".format(
            self.z_shape, np.prod(self.z_shape)))

        # z to block_in
        self.conv_in = torch.nn.Conv2d(z_channels,
                                       block_in,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = make_res(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,res_type=res_type)
        self.mid.attn_1 = make_attn(block_in, attn_type=attn_type)
        self.mid.block_2 = make_res(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,res_type=res_type)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch*ch_mult[i_level]
            for i_block in range(self.num_res_blocks+1):
                block.append(make_res(in_channels=block_in,
                                         out_channels=block_out,
                                         temb_channels=self.temb_ch,
                                         dropout=dropout,res_type=res_type))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(make_attn(block_in, attn_type=attn_type))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                if freup_type:
                    up.upsample = fresadd(block_in, freup_type)
                else:
                    up.upsample  = Upsample(block_in, True)
                curr_res = curr_res * 2
            self.up.insert(0, up) # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv2d(block_in,
                                        out_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, z):
        #assert z.shape[1:] == self.z_shape[1:]
        self.last_z_shape = z.shape

        # timestep embedding
        temb = None

        # z to block_in
        h = self.conv_in(z)

        # middle
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks+1):
                h = self.up[i_level].block[i_block](h)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        if self.give_pre_end:
            return h

        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        if self.tanh_out:
            h = torch.tanh(h)
        return h
    

    
class Encoder(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult=(1,2,4,8), num_res_blocks,
                 attn_resolutions, dropout=0.0, resamp_with_conv=True, in_channels,
                 resolution, z_channels, double_z=True, use_linear_attn=False, attn_type="vanilla",res_type="vanilla",
                 **ignore_kwargs):
        super().__init__()
        if use_linear_attn: attn_type = "linear"
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # downsampling
        self.conv_in = torch.nn.Conv2d(in_channels,
                                       self.ch,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(make_res(in_channels=block_in,
                                         out_channels=block_out,
                                         temb_channels=self.temb_ch,
                                         dropout=dropout,res_type=res_type))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(make_attn(block_in, attn_type=attn_type))
            down = nn.Module()
            down.block = block
            down.attn = attn

            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = make_res(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,res_type=res_type)
        self.mid.attn_1 = make_attn(block_in, attn_type=attn_type)
        self.mid.block_2 = make_res(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,res_type=res_type)

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv2d(block_in,
                                        2 * z_channels if double_z else z_channels,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x):
        # timestep embedding
        temb = None

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1])

                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]

        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h

if __name__ == '__main__':
    import yaml
    with open("/code/UHD-allinone/options/all-in-one/VAE_dwt.yml") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)["network_g"]
    config.pop('type')
    # config['ddconfig']['res_type'] = "Res_four2"
    model = dwt_aio(dim=16, n_blocks=8, ffn_scale=2.0, upscaling_factor=8,dwt_dim=3,num_heads=3,mid_dim=36,
                         vae_weight='/model/liuyidi/VAE/UHD-allinone/experiments/vae_dwt8_3|2/models/net_g_latest.pth',
                         config='/model/liuyidi/VAE/UHD-allinone/experiments/vae_dwt8_3|2/VAE_dwt.yml').to('cuda')
    para_num = sum([param.nelement() for param in model.parameters() if param.requires_grad])
    print(f"para_num:{para_num}")
    from thop import profile
    from thop import clever_format
    input = torch.randn(1,3,256,256).cuda()
    flops,params = profile(model,inputs=(input,))
    flops,params = clever_format([flops,params], "%.3f")
    print(f"params:{params},flops:{flops}")
    output = model(input)