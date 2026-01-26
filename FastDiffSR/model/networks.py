import functools
import logging
import torch
import torch.nn as nn
from torch.nn import init
from torch.nn import modules
logger = logging.getLogger('base')
####################
# initialize
####################


def weights_init_normal(m, std=0.02):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.normal_(m.weight.data, 1.0, std)  # BN also uses norm
        init.constant_(m.bias.data, 0.0)


def weights_init_kaiming(m, scale=1):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def init_weights(net, init_type='kaiming', scale=1, std=0.02):
    # scale for 'kaiming', std for 'normal'.
    logger.info('Initialization method [{:s}]'.format(init_type))
    if init_type == 'normal':
        weights_init_normal_ = functools.partial(weights_init_normal, std=std)
        net.apply(weights_init_normal_)
    elif init_type == 'kaiming':
        weights_init_kaiming_ = functools.partial(
            weights_init_kaiming, scale=scale)
        net.apply(weights_init_kaiming_)
    elif init_type == 'orthogonal':
        net.apply(weights_init_orthogonal)
    else:
        raise NotImplementedError(
            'initialization method [{:s}] not implemented'.format(init_type))


####################
# define network
####################

# Generator
def define_G(opt):
    model_opt = opt['model']
    if model_opt['which_model_G'] == 'ddpm':
        from .ddpm_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'tesr':
        from .tesr_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'gdp':
        from .gdp_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'fastdiffsr':
        from .fastdiffsr_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'mydiffsr':
        from .mydiffsr_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'exdiffsr':
        from .exdiffsr_modules import diffusion, unet
    if ('norm_groups' not in model_opt['unet']) or model_opt['unet']['norm_groups'] is None:
        model_opt['unet']['norm_groups']=32
    unet_kwargs = dict(
        in_channel=model_opt['unet']['in_channel'],
        out_channel=model_opt['unet']['out_channel'],
        norm_groups=model_opt['unet']['norm_groups'],
        inner_channel=model_opt['unet']['inner_channel'],
        channel_mults=model_opt['unet']['channel_multiplier'],
        attn_res=model_opt['unet']['attn_res'],
        res_blocks=model_opt['unet']['res_blocks'],
        dropout=model_opt['unet']['dropout'],
        image_size=model_opt['diffusion']['image_size']
    )
    if model_opt['which_model_G'] == 'mydiffsr':
        unet_kwargs.update(dict(
            use_rssb=model_opt['unet'].get('use_rssb', True),
            rssb_res=model_opt['unet'].get('rssb_res', 64),
            rssb_in_down=model_opt['unet'].get('rssb_in_down', True),
            rssb_in_mid=model_opt['unet'].get('rssb_in_mid', True),
            mamba_d_state=model_opt['unet'].get('mamba_d_state', 16),
            mamba_d_conv=model_opt['unet'].get('mamba_d_conv', 3),
            mamba_expand=model_opt['unet'].get('mamba_expand', 2),
            rssb_drop_path=model_opt['unet'].get('rssb_drop_path', 0.0)
        ))
    elif model_opt['which_model_G'] == 'exdiffsr':
        unet_kwargs.update(dict(
            # RSSB (MambaIR) 参数
            use_rssb=model_opt['unet'].get('use_rssb', True),
            rssb_res=model_opt['unet'].get('rssb_res', 64),
            rssb_in_down=model_opt['unet'].get('rssb_in_down', True),
            rssb_in_mid=model_opt['unet'].get('rssb_in_mid', True),
            mamba_d_state=model_opt['unet'].get('mamba_d_state', 16),
            mamba_d_conv=model_opt['unet'].get('mamba_d_conv', 3),
            mamba_expand=model_opt['unet'].get('mamba_expand', 2),
            rssb_drop_path=model_opt['unet'].get('rssb_drop_path', 0.0),
            # HAT 参数
            use_hat=model_opt['unet'].get('use_hat', True),
            hat_res=model_opt['unet'].get('hat_res', 128),
            hat_in_up=model_opt['unet'].get('hat_in_up', True),
            hat_num_heads=model_opt['unet'].get('hat_num_heads', 4),
            hat_window_size=model_opt['unet'].get('hat_window_size', 8),
            hab_depth=model_opt['unet'].get('hab_depth', 2),
            hat_mlp_ratio=model_opt['unet'].get('hat_mlp_ratio', 4.),
            hat_drop_path=model_opt['unet'].get('hat_drop_path', 0.0)
        ))
    model = unet.UNet(**unet_kwargs)
    netG = diffusion.GaussianDiffusion(
        model,
        image_size=model_opt['diffusion']['image_size'],
        channels=model_opt['diffusion']['channels'],
        loss_type='l1',    # L1 or L2
        conditional=model_opt['diffusion']['conditional'],
        schedule_opt=model_opt['beta_schedule']['train'],
        scale=int(256/int(opt['datasets']['train']['l_resolution']))
    )
    if opt['phase'] == 'train':
        init_weights(netG, init_type='orthogonal')
    if opt['gpu_ids'] and opt['distributed']:
        assert torch.cuda.is_available()
        netG = nn.DataParallel(netG)
    return netG
