## USER 🧑‍💻

This is the Gemini CLI. We are setting up the context for our chat.
Today's date is 2026年1月5日星期一 (formatted according to the user's locale).
My operating system is: linux
The project's temporary directory is: /home/bd/.gemini/tmp/66645b9f8f63f050ca69bd0d20d27569064c8f91fbb37e4a5129bc7a7f83c578
I'm currently working in the directory: /home/bd/super_resolution/FastDiffSR
Here is the folder structure of the current working directories:

Showing up to 200 items (files + folders). Folders or files indicated with ... contain more items not shown, were ignored, or the display limit (200 items) was reached.

/home/bd/super_resolution/FastDiffSR/
├───.gitignore
├───environment.yml
├───README.md
├───requirements.txt
├───test.txt
├───.git/...
├───.idea/
│   └───inspectionProfiles/...
├───.vscode/
│   └───launch.json
├───FastDiffSR/
│   ├───FID.py
│   ├───infer.py
│   ├───sr_mfe.py
│   ├───checkpoint/
│   │   ├───x4/...
│   │   └───x8/...
│   ├───config/
│   │   ├───sr_ddpm_infer_x4.json
│   │   ├───sr_ddpm_test_32_256.json
│   │   ├───sr_ddpm_test_64_256.json
│   │   ├───sr_ddpm_train_32_256.json
│   │   ├───sr_ddpm_train_64_256.json
│   │   ├───sr_fastdiffsr_infer_x4.json
│   │   ├───sr_fastdiffsr_test_32_256.json
│   │   ├───sr_fastdiffsr_test_64_256.json
│   │   ├───sr_fastdiffsr_train_32_256.json
│   │   ├───sr_fastdiffsr_train_64_256.json
│   │   ├───sr_gdp_infer_x4.json
│   │   ├───sr_gdp_test_32_256.json
│   │   ├───sr_gdp_test_64_256.json
│   │   ├───sr_gdp_train_32_256.json
│   │   ├───sr_gdp_train_64_256.json
│   │   ├───sr_tesr_infer_x4.json
│   │   ├───sr_tesr_test_32_256.json
│   │   ├───sr_tesr_test_64_256.json
│   │   ├───sr_tesr_train_32_256.json
│   │   └───sr_tesr_train_64_256.json
│   ├───core/
│   │   ├───logger.py
│   │   ├───metrics.py
│   │   ├───wandb_logger.py
│   │   └───__pycache__/
│   ├───data/
│   │   ├───__init__.py
│   │   ├───LRHR_dataset.py
│   │   ├───prepare_data_mfe_dm.py
│   │   ├───prepare_val_set.py
│   │   ├───util.py
│   │   └───__pycache__/
│   ├───dataset/
│   │   ├───Test/...
│   │   ├───Test_Potsdam_64_256/...
│   │   ├───Test_Toronto_64_256/...
│   │   ├───Train/...
│   │   ├───Train_32_256/...
│   │   ├───Train_64_256/...
│   │   ├───UCM_128_512/...
│   │   └───val_64_256/...
│   ├───EDiffSR/
│   │   └───codes/
│   │       ├───config/
│   │       │   └───sisr/
│   │       │       ├───options.py
│   │       │       ├───test.py
│   │       │       ├───train.py
│   │       │       ├───models/
│   │       │       │   ├───__init__.py
│   │       │       │   ├───base_model.py
│   │       │       │   ├───denoising_model.py
│   │       │       │   ├───lr_scheduler.py
│   │       │       │   ├───networks.py
│   │       │       │   ├───optimizer.py
│   │       │       │   └───modules/
│   │       │       │       ├───__init__.py
│   │       │       │       ├───DenoisingNAFNet_arch.py
│   │       │       │       ├───DenoisingUNet_arch.py
│   │       │       │       ├───loss.py
│   │       │       │       └───module_util.py
│   │       │       └───options/
│   │       │           ├───test/
│   │       │           │   ├───setting_mfe_Test_x4.yml
│   │       │           │   └───setting_mfe_Test_x8.yml
│   │       │           └───train/
│   │       │               ├───setting_mfe_Train_x4.yml
│   │       │               └───setting_mfe_Train_x8.yml
│   │       ├───data/
│   │       │   ├───__init__.py
│   │       │   ├───BokehLQ_dataset.py
│   │       │   ├───BokehLQGT_dataset.py
│   │       │   ├───data_sampler.py
│   │       │   ├───GT_dataset.py
│   │       │   ├───LQ_dataset.py
│   │       │   ├───LQGT_dataset.py
│   │       │   ├───StereoLQ_dataset.py
│   │       │   ├───StereoLQGT_dataset.py
│   │       │   └───util.py
│   │       └───utils/
│   │           ├───__init__.py
│   │           ├───deg_utils.py
│   │           ├───file_utils.py
│   │           ├───img_utils.py
│   │           └───sde_utils.py
│   ├───experiments/
│   │   ├───sr_fastdiffsr_infer_UCMx4_251226_222132/...
│   │   ├───sr_fastdiffsr_infer_UCMx4_251229_171815/...
│   │   ├───sr_fastdiffsr_test_64_256_251226_150001/...
│   │   ├───sr_fastdiffsr_test_64_256_251226_165343/...
│   │   ├───sr_fastdiffsr_test_64_256_251229_210346/...
│   │   ├───sr_fastdiffsr_test_64_256_251230_161207_Potsdam/...
│   │   ├───sr_fastdiffsr_test_64_256_251230_171358_Toronto/...
│   │   ├───sr_fastdiffsr_test_64_256_251230_171358_Toronto_fid/...
│   │   ├───sr_fastdiffsr_train_32_256_251230_190920/...
│   │   ├───sr_fastdiffsr_train_32_256_251230_192231/...
│   │   ├───sr_fastdiffsr_train_64_256_251223_214158/...
│   │   └───sr_fastdiffsr_train_64_256_251224_002834/...
│   ├───model/
│   │   ├───__init__.py
│   │   ├───base_model.py
│   │   ├───model.py
│   │   ├───networks.py
│   │   ├───__pycache__/
│   │   ├───ddpm_modules/
│   │   │   ├───diffusion.py
│   │   │   └───unet.py
│   │   ├───fastdiffsr_modules/
│   │   │   ├───diffusion.py
│   │   │   ├───unet.py
│   │   │   └───__pycache__/
│   │   ├───gdp_modules/
│   │   │   ├───diffusion.py
│   │   │   └───unet.py
│   │   └───tesr_modules/
│   │       ├───diffusion.py
│   │       └───unet.py
│   └───MSI_SR_model/
│       ├───main_hat.py
│       ├───main_hsenet.py
│       ├───main_ndsrgan.py
│       ├───main_swinir.py
│       ├───main_transenet.py
│       ├───data/
│       │   ├───data.py
│       │   └───dataset.py
│       ├───model/
│       │   ├───base_networks.py
│       │   ├───hat.py
│       │   ├───hsenet.py
│       │   ├───ndsrgan.py
│       │   ├───swinir.py
│       │   ├───transenet.py
│       │   ├───transformer.py
│       │   └───util.py
│       └───utils/
│           ├───__init__.py
│           ├───logger.py
│           ├───utils.py
│           └───PerceptualSimilarity/
│               ├───__init__.py
│               ├───base_model.py
│               ├───dist_model.py
│               ├───networks_basic.py
│               ├───pretrained_networks.py
│               ├───test_network.py
│               └───weights/
│                   ├───v0.0/
│                   │   ├───alex.pth
│                   │   ├───squeeze.pth
│                   │   └───vgg.pth
│                   └───v0.1/
│                       ├───alex.pth
│                       ├───squeeze.pth
│                       └───vgg.pth
├───results_img/
│   ├───FastDiffSR_5.1_result.png
│   ├───FastDiffSR_5.2_result.png
│   ├───FastDiffSR_model.png
│   └───UCM_infer_result.png
└───tools/
    └───tool.py

Reminder: Do not return an empty response when a tool call is required.

My setup is complete. I will provide my first command in the next turn.

---

## USER 🧑‍💻

对于fastdiffsr这个模型，还能对这个模型作何改进？至少给出九种改进方案，每个方案包括改进解决的问题、解决的方法、改进的主要部分示例代码，最好能基于现有的论文文献资料，代码能够在现有基础上比较容易修改。模型文件主要在： @FastDiffSR/model/fastdiffsr_modules/** 。参考的现有模型结构输出在 @FastDiffSR/experiments/sr_fastdiffsr_train_32_256_251230_192231/logs/train.log 中。
--- Content from referenced files ---
Content from @FastDiffSR/model/fastdiffsr_modules/diffusion.py:
import math
import torch
from torch import device, nn, einsum
import torch.nn.functional as F
from inspect import isfunction
from functools import partial
import numpy as np
from tqdm import tqdm
from torch.autograd import Variable
from .unet import *


def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(
        linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas


def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == 'quad':
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5,
                            n_timestep, dtype=np.float64) ** 2
    elif schedule == 'linear':
        betas = np.linspace(linear_start, linear_end,
                            n_timestep, dtype=np.float64)
    elif schedule == 'warmup10':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.1)
    elif schedule == 'warmup50':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.5)
    elif schedule == 'const':
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    elif schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1. / np.linspace(n_timestep,
                                 1, n_timestep, dtype=np.float64)
    elif schedule == "cosine":
        timesteps = (
            torch.arange(n_timestep + 1, dtype=torch.float64) /
            n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)

    elif schedule == "linear_cosine":
        betas1 = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)

        steps = n_timestep + 1
        x = np.linspace(0, steps, steps)
        alphas_cumprod = np.cos(((x / steps) + cosine_s) / (1 + cosine_s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas2 = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas2 = np.clip(betas2, a_min=0, a_max=0.999)

        betas = np.add(betas1, np.add(betas2, betas2))
        betas = np.clip(betas, a_min=0, a_max=0.999)
    else:
        raise NotImplementedError(schedule)
    return betas


# gaussian diffusion trainer class

def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        denoise_fn,
        image_size,
        channels=3,
        loss_type='l1',
        conditional=True,
        schedule_opt=None,
        scale=4
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.denoise_fn = denoise_fn
        self.loss_type = loss_type
        self.conditional = conditional

        if schedule_opt is not None:
            pass
            # self.set_new_noise_schedule(schedule_opt)

    def set_loss(self, device):
        if self.loss_type == 'l1':
            self.loss_func = nn.L1Loss(reduction='sum').to(device)
        elif self.loss_type == 'l2':
            self.loss_func = nn.MSELoss(reduction='sum').to(device)
        else:
            raise NotImplementedError()

    def set_new_noise_schedule(self, schedule_opt, device):
        to_torch = partial(torch.tensor, dtype=torch.float32, device=device)
        betas = make_beta_schedule(
            schedule=schedule_opt['schedule'],
            n_timestep=schedule_opt['n_timestep'],
            linear_start=schedule_opt['linear_start'],
            linear_end=schedule_opt['linear_end'])
        betas = betas.detach().cpu().numpy() if isinstance(
            betas, torch.Tensor) else betas
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod_prev = np.sqrt(
            np.append(1., alphas_cumprod))

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev',
                             to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod',
                             to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                             to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod',
                             to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod',
                             to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod',
                             to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * \
            (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer('posterior_variance',
                             to_torch(posterior_variance))
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(
            np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def predict_start_from_noise(self, x_t, t, noise):
        return self.sqrt_recip_alphas_cumprod[t] * x_t - \
            self.sqrt_recipm1_alphas_cumprod[t] * noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = self.posterior_mean_coef1[t] * \
            x_start + self.posterior_mean_coef2[t] * x_t
        posterior_log_variance_clipped = self.posterior_log_variance_clipped[t]
        return posterior_mean, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool, condition_x=None):
        batch_size = x.shape[0]
        noise_level = torch.FloatTensor(
            [self.sqrt_alphas_cumprod_prev[t+1]]).repeat(batch_size, 1).to(x.device)
        if condition_x is not None:
            x_recon = self.predict_start_from_noise(
                x, t=t, noise=self.denoise_fn(torch.cat([condition_x, x], dim=1), noise_level))
        else:
            x_recon = self.predict_start_from_noise(
                x, t=t, noise=self.denoise_fn(x, noise_level))

        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, clip_denoised=True, condition_x=None):
        model_mean, model_log_variance = self.p_mean_variance(
            x=x, t=t, clip_denoised=clip_denoised, condition_x=condition_x)
        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        return model_mean + noise * (0.5 * model_log_variance).exp()

    @torch.no_grad()
    def p_sample_loop(self, x_in, continous=False):
        device = self.betas.device
        sample_inter = (1 | (self.num_timesteps//10))
        if not self.conditional:
            shape = x_in.shape
            img = torch.randn(shape, device=device)
            ret_img = img
            for i in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
                img = self.p_sample(img, i)
                if i % sample_inter == 0:
                    ret_img = torch.cat([ret_img, img], dim=0)
        else:
            x = x_in
            shape = x.shape
            img = torch.randn(shape, device=device)
            ret_img = x
            for i in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
                img = self.p_sample(img, i, condition_x=x)
                if i % sample_inter == 0:
                    ret_img = torch.cat([ret_img, img], dim=0)

            img = self.res2img(img, x_in)
            for j in range(len(ret_img)):
                ret_img[j] = self.res2img(ret_img[j], x_in)

        if continous:
            return ret_img
        else:
            return img

    @torch.no_grad()
    def sample(self, batch_size=1, continous=False):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, image_size, image_size), continous)

    @torch.no_grad()
    def super_resolution(self, x_in, continous=False):
        return self.p_sample_loop(x_in, continous)

    def q_sample(self, x_start, continuous_sqrt_alpha_cumprod, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))

        # random gama
        return (
            continuous_sqrt_alpha_cumprod * x_start +
            (1 - continuous_sqrt_alpha_cumprod**2).sqrt() * noise
        )

    def p_losses(self, x_in, noise=None):
        x_hr = x_in['HR']
        img_lr_up = x_in['SR']
        x_start = self.img2res(x_hr, img_lr_up)
        [b, c, h, w] = x_start.shape

        t = np.random.randint(1, self.num_timesteps + 1)
        continuous_sqrt_alpha_cumprod = torch.FloatTensor(
            np.random.uniform(
                self.sqrt_alphas_cumprod_prev[t-1],
                self.sqrt_alphas_cumprod_prev[t],
                size=b
            )
        ).to(x_start.device)
        continuous_sqrt_alpha_cumprod = continuous_sqrt_alpha_cumprod.view(
            b, -1)

        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(
            x_start=x_start, continuous_sqrt_alpha_cumprod=continuous_sqrt_alpha_cumprod.view(-1, 1, 1, 1), noise=noise)

        if not self.conditional:
            x_recon = self.denoise_fn(x_noisy, continuous_sqrt_alpha_cumprod)
        else:
            x_recon = self.denoise_fn(
                torch.cat([x_in['SR'], x_noisy], dim=1), continuous_sqrt_alpha_cumprod)

        loss = self.loss_func(noise, x_recon)
        return loss

    def forward(self, x, *args, **kwargs):
        return self.p_losses(x, *args, **kwargs)

    def res2img(self, img_, img_lr_up, clip_input=None):
        if clip_input is None:
            clip_input = True
        if clip_input:
            img_ = img_.clamp(-1, 1)
        img_ = img_ / 2.0 + img_lr_up
        return img_

    def img2res(self, x, img_lr_up, clip_input=None):
        if clip_input is None:
            clip_input = True
        x = (x - img_lr_up) * 2.0
        if clip_input:
            x = x.clamp(-1, 1)
        return x
Content from @FastDiffSR/model/fastdiffsr_modules/unet.py:
import math
import torch
from torch import nn
import torch.nn.functional as F
from inspect import isfunction
from torchvision.models import vgg19
from torch.autograd import Variable
from math import exp
from einops import rearrange


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

# PositionalEncoding Source： https://github.com/lmnt-com/wavegrad/blob/master/src/wavegrad/model.py
class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(
            1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        encoding = torch.cat(
            [torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=False):
        super(FeatureWiseAffine, self).__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels*(1+self.use_affine_level))
        )

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.noise_func(noise_embed).view(
                batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        else:
            x = x + self.noise_func(noise_embed).view(batch, -1, 1, 1)
        return x


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        #self.up = nn.Upsample(scale_factor=2, mode="bicubic")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


# building block modules


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            #Mish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1)
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, noise_level_emb_dim=None, dropout=0, use_affine_level=False, norm_groups=32):
        super().__init__()
        self.noise_func = FeatureWiseAffine(
            noise_level_emb_dim, dim_out, use_affine_level)

        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(
            dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        b, c, h, w = x.shape
        h = self.block1(x)
        h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)

##########################  通道注意力和空间注意力  ############################
class CLAM(nn.Module):
    def __init__(self, in_planes, ratio=16, pool_mode='Avg|Max'):
        super(CLAM, self).__init__()
        self.pool_mode = pool_mode
        if pool_mode.find('Avg') != -1:
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
        if pool_mode.find('Max') != -1:
            self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()
        # self.gamma = Parameter(torch.zeros(1))

    def forward(self, x):
        if self.pool_mode == 'Avg':
            out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        elif self.pool_mode == 'Max':
            out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        elif self.pool_mode == 'Avg|Max':
            avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
            max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
            out = avg_out + max_out
        out = self.sigmoid(out) * x
        return out

class SLAM(nn.Module):
    def __init__(self, kernel_size=7, pool_mode='Avg|Max'):
        super(SLAM, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.pool_mode = pool_mode
        if pool_mode == 'Avg|Max':
            self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        else:
            self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if self.pool_mode == 'Avg':
            out = torch.mean(x, dim=1, keepdim=True)
        elif self.pool_mode == 'Max':
            out, _ = torch.max(x, dim=1, keepdim=True)
        elif self.pool_mode == 'Avg|Max':
            avg_out = torch.mean(x, dim=1, keepdim=True)
            max_out, _ = torch.max(x, dim=1, keepdim=True)
            out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv1(out)) * x
        return out

class SelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)  # bhdyx

        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input

class ResnetBlocWithAttn(nn.Module):
    def __init__(self, dim, dim_out, *, noise_level_emb_dim=None, norm_groups=32, dropout=0, with_attn=False):
        super().__init__()
        self.with_attn = with_attn
        self.res_block = ResnetBlock(
            dim, dim_out, noise_level_emb_dim, norm_groups=norm_groups, dropout=dropout)
        self.conv = nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=True)
        if with_attn:
            self.ca = CLAM(dim_out, pool_mode='Avg|Max')
            self.sa = SLAM(kernel_size=7, pool_mode='Avg|Max')

    def forward(self, x, time_emb):
        x = self.res_block(x, time_emb)
        if(self.with_attn):
            x = self.ca(x)
            x = self.sa(x)
        return x

class UNet(nn.Module):
    def __init__(
        self,
        in_channel=6,
        out_channel=3,
        inner_channel=32,
        norm_groups=32,
        channel_mults=(1, 2, 4, 4),
        attn_res=(8),
        res_blocks=3,
        dropout=0,
        with_noise_level_emb=True,
        image_size=256
    ):
        super().__init__()

        if with_noise_level_emb:
            noise_level_channel = inner_channel
            self.noise_level_mlp = nn.Sequential(
                PositionalEncoding(inner_channel),
                nn.Linear(inner_channel, inner_channel * 4),
                Swish(),
                #Mish(),
                nn.Linear(inner_channel * 4, inner_channel)
            )
        else:
            noise_level_channel = None
            self.noise_level_mlp = None

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = image_size
        downs = [nn.Conv2d(in_channel, inner_channel,
                           kernel_size=3, padding=1)]
        for ind in range(num_mults):
            is_last = (ind == num_mults - 1)
            use_attn = False  # True
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks):
                downs.append(ResnetBlocWithAttn(
                    pre_channel, channel_mult, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups, dropout=dropout, with_attn=use_attn))
                feat_channels.append(channel_mult)
                pre_channel = channel_mult
            if not is_last:
                downs.append(Downsample(pre_channel))
                feat_channels.append(pre_channel)
                now_res = now_res//2
        self.downs = nn.ModuleList(downs)

        self.mid = nn.ModuleList([
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups,
                               dropout=dropout, with_attn=True),
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups,
                               dropout=dropout, with_attn=False)
        ])

        ups = []
        for ind in reversed(range(num_mults)):
            is_last = (ind < 1)
            use_attn = False  # True
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks+1):
                ups.append(ResnetBlocWithAttn(
                    pre_channel+feat_channels.pop(), channel_mult, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups,
                        dropout=dropout, with_attn=use_attn))
                pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res = now_res*2

        self.ups = nn.ModuleList(ups)

        self.final_conv = Block(pre_channel, default(out_channel, in_channel), groups=norm_groups)

    def forward(self, x, time):
        t = self.noise_level_mlp(time) if exists(
            self.noise_level_mlp) else None

        feats = []
        for layer in self.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
            feats.append(x)

        for layer in self.mid:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)

        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(torch.cat((x, feats.pop()), dim=1), t)
            else:
                x = layer(x)

        return self.final_conv(x)
--- End of content ---

---

## MODEL ✨

好的，针对 FastDiffSR 模型，结合现有的研究和代码库，我为您整理了九种可能的改进方案。这些方案旨在解决特定问题，并提供了核心的实现思路和代码示例，以便于您在现有基础上进行修改。

---

### 改进方案概述

以下是从**扩散过程**、**网络结构**和**损失函数**三个方面提出的九种改进策略：

1.  **DDIM 采样 (Denoising Diffusion Implicit Models)**: 解决原生 DDPM 采样速度慢的问题。
2.  **分类器无关引导 (Classifier-Free Guidance)**: 提升生成样本的质量和与条件的符合度。
3.  **引入感知损失 (Perceptual Loss)**: 改善生成图像的视觉真实感，使其更符合人眼感知。
4.  **引入对抗性损失 (Adversarial Loss)**: 进一步增强生成细节的真实感和清晰度。
5.  **交叉注意力注入条件 (Cross-Attention for Conditioning)**: 更有效地融合低分辨率图像特征，而非简单拼接。
6.  **更高效的 U-Net 模块 (NAFNet-style Blocks)**: 使用更现代、高效的卷积块代替标准 ResNet 块，提升性能。
7.  **学习扩散过程的方差 (Learned Variance)**: 让模型学习噪声调度的方差，以获得更好的生成效果。
8.  **引入频域损失 (Frequency Domain Loss)**: 在频率层面约束模型，帮助恢复更多高频细节。
9.  **在低分辨率特征图上使用自注意力 (Self-Attention on Low-Res Feature Maps)**: 增强模型对全局信息的建模能力。

---

### 详细改进方案

#### 1. DDIM 采样 (Denoising Diffusion Implicit Models)

*   **解决的问题**: DDPM（模型中当前使用的）采样过程需要模拟完整的马尔可夫链（如 1000 步），速度很慢。DDIM 允许以更大的步长进行采样（如 50-100 步），大大加快了推理速度，同时对质量影响很小。
*   **解决方法**: 修改采样循环，使用 DDIM 的确定性采样公式替代 DDPM 的随机采样公式。该公式直接从 $x_t$ 预测 $x_{t-1}$，而无需添加随机噪声。
*   **改进的主要部分示例代码 (在 `FastDiffSR/model/fastdiffsr_modules/diffusion.py` 中添加或修改)**:

```python
# In GaussianDiffusion class in diffusion.py

@torch.no_grad()
def ddim_sample(self, x, t, t_prev, clip_denoised=True, condition_x=None):
    # 预测噪声
    if condition_x is not None:
        noise_pred = self.denoise_fn(torch.cat([condition_x, x], dim=1), t)
    else:
        noise_pred = self.denoise_fn(x, t)

    # 预测 x_0
    x_start = self.predict_start_from_noise(x, t, noise_pred)

    if clip_denoised:
        x_start.clamp_(-1., 1.)

    # 获取 alpha_t 和 alpha_{t-1}
    alpha_prod_t = self.alphas_cumprod[t]
    alpha_prod_t_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0).to(x.device)
    
    # DDIM 采样公式
    # x_{t-1} 的方向
    pred_x_direction = (1. - alpha_prod_t_prev).sqrt() * noise_pred
    
    # x_{t-1} 的最终形式
    x_prev = alpha_prod_t_prev.sqrt() * x_start + pred_x_direction
    
    return x_prev

@torch.no_grad()
def ddim_sample_loop(self, x_in, n_steps=50):
    device = self.betas.device
    shape = x_in.shape
    img = torch.randn(shape, device=device)
    
    # 定义采样时间步
    times = torch.linspace(-1, self.num_timesteps - 1, steps=n_steps + 1).round().int().to(device)
    times = list(reversed(times.tolist()))
    time_pairs = list(zip(times[:-1], times[1:])) # (t, t-1) pairs

    for t, t_prev in tqdm(time_pairs, desc='DDIM sampling loop'):
        t_tensor = torch.full((shape[0],), t, device=device, dtype=torch.long)
        img = self.ddim_sample(img, t_tensor, t_prev, condition_x=x_in)

    return self.res2img(img, x_in)

# 你需要调用 ddim_sample_loop 而不是 p_sample_loop
```

#### 2. 分类器无关引导 (Classifier-Free Guidance)

*   **解决的问题**: 提升条件扩散模型的生成质量，使生成结果更贴近文本或图像条件，但会牺牲一些多样性。
*   **解决方法**: 在训练期间，以一定概率（如 10-20%）将条件输入（`x_in['SR']`）置为空或零。在推理时，同时计算有条件和无条件下的噪声预测，并将其线性组合（外推）来引导采样方向。
*   **改进的主要部分示例代码**:

```python
# 训练部分修改: in p_losses of diffusion.py
def p_losses(self, x_in, noise=None):
    # ... (原有代码)
    
    # Classifier-Free Guidance training
    prob = 0.1 # 10% dropout probability
    if torch.rand(1) < prob:
        # 使用一个空的条件
        conditional_input = torch.zeros_like(x_in['SR'])
    else:
        conditional_input = x_in['SR']

    x_recon = self.denoise_fn(
        torch.cat([conditional_input, x_noisy], dim=1), continuous_sqrt_alpha_cumprod)
    
    loss = self.loss_func(noise, x_recon)
    return loss

# 推理部分修改: in p_sample of diffusion.py
@torch.no_grad()
def p_sample(self, x, t, clip_denoised=True, condition_x=None, guidance_scale=7.5):
    batch_size = x.shape[0]
    # 同时计算有条件和无条件预测
    uncond_noise_pred = self.denoise_fn(torch.cat([torch.zeros_like(condition_x), x], dim=1), t)
    cond_noise_pred = self.denoise_fn(torch.cat([condition_x, x], dim=1), t)
    
    # 结合预测
    noise_pred = uncond_noise_pred + guidance_scale * (cond_noise_pred - uncond_noise_pred)
    
    x_recon = self.predict_start_from_noise(x, t=t, noise=noise_pred)

    if clip_denoised:
        x_recon.clamp_(-1., 1.)

    model_mean, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
    
    noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
    return model_mean + noise * (0.5 * posterior_log_variance).exp()
```

#### 3. 引入感知损失 (Perceptual Loss)

*   **解决的问题**: 仅使用 L1 或 L2 损失会导致图像过于平滑，缺乏高频纹理细节。感知损失（如 LPIPS）利用预训练网络（如 VGG）的深层特征来计算损失，更符合人类视觉感知。
*   **解决方法**: 在计算总损失时，额外加入一个 LPIPS 损失项。这需要一个预训练的 LPIPS 模型。
*   **改进的主要部分示例代码**:

```python
# 需要先 pip install lpips
import lpips

# 在 GaussianDiffusion 的 __init__ 中
self.lpips_loss_fn = lpips.LPIPS(net='vgg').to(device)

# 在 p_losses 中
def p_losses(self, x_in, noise=None):
    # ... (原有代码)
    x_recon_noise = self.denoise_fn(torch.cat([x_in['SR'], x_noisy], dim=1), continuous_sqrt_alpha_cumprod)
    
    # L1 loss (主损失)
    l1_loss = self.loss_func(noise, x_recon_noise)
    
    # Perceptual loss
    # 从噪声预测出 x_0
    x_0_pred = self.predict_start_from_noise(x_noisy, t, x_recon_noise)
    # 转换回图像空间
    img_pred = self.res2img(x_0_pred, x_in['SR'])
    img_gt = x_in['HR']
    
    perceptual_loss = self.lpips_loss_fn(img_pred, img_gt).mean()
    
    # 加权求和
    total_loss = l1_loss + 0.8 * perceptual_loss
    return total_loss
```

#### 4. 引入对抗性损失 (Adversarial Loss)

*   **解决的问题**: 即使有感知损失，图像有时仍会缺乏真实感。GAN 损失通过训练一个判别器来区分生成图像和真实图像，迫使生成器产生更难以分辨的逼真纹理。
*   **解决方法**: 设计一个判别器网络（如 PatchGAN），并将其与生成器（U-Net）进行对抗训练。
*   **改进的主要部分示例代码**:

```python
# 定义一个简单的 PatchGAN 判别器
class NLayerDiscriminator(nn.Module):
    # ... (这是一个标准的 PatchGAN 实现, 此处省略)

# 在训练脚本中
generator = GaussianDiffusion(...)
discriminator = NLayerDiscriminator(input_nc=3).to(device)
optimizer_g = torch.optim.Adam(generator.parameters(), ...)
optimizer_d = torch.optim.Adam(discriminator.parameters(), ...)
adversarial_loss = nn.BCEWithLogitsLoss()

# 训练循环中
# --- 训练生成器 ---
optimizer_g.zero_grad()
# ... (计算 l1_loss, perceptual_loss)
# 从噪声预测 x_0 并转换到图像
img_pred = ... # 同方案3
# GAN loss for generator
pred_fake = discriminator(img_pred)
loss_g_gan = adversarial_loss(pred_fake, torch.ones_like(pred_fake))
total_g_loss = l1_loss + 0.8 * perceptual_loss + 0.1 * loss_g_gan
total_g_loss.backward()
optimizer_g.step()

# --- 训练判别器 ---
optimizer_d.zero_grad()
# 真实图像
pred_real = discriminator(x_in['HR'])
loss_d_real = adversarial_loss(pred_real, torch.ones_like(pred_real))
# 虚假图像
pred_fake = discriminator(img_pred.detach())
loss_d_fake = adversarial_loss(pred_fake, torch.zeros_like(pred_fake))
total_d_loss = (loss_d_real + loss_d_fake) * 0.5
total_d_loss.backward()
optimizer_d.step()
```

#### 5. 交叉注意力注入条件 (Cross-Attention for Conditioning)

*   **解决的问题**: 将低分辨率（LR）图像作为条件时，简单的通道拼接（`torch.cat`）可能不是最高效的融合方式。交叉注意力机制允许 U-Net 的解码器在每个尺度上“查询”LR 图像的特征，实现更精细的对齐和信息利用。
*   **解决方法**: 1. 用一个小型编码器提取 LR 图像的特征。2. 在 U-Net 的 `ResnetBlocWithAttn`（或一个新模块）中加入交叉注意力层，该层将 U-Net 自身的特征作为 Query，LR 特征作为 Key 和 Value。
*   **改进的主要部分示例代码 (在 `unet.py` 中)**:

```python
# 定义交叉注意力层
class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim, heads=8, dim_head=64):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.to_q = nn.Linear(query_dim, heads * dim_head, bias=False)
        self.to_kv = nn.Linear(context_dim, heads * dim_head * 2, bias=False)
        self.to_out = nn.Linear(heads * dim_head, query_dim)

    def forward(self, x, context): # x: query, context: key/value
        h = self.heads
        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        
        sim = torch.einsum('b i d, b j d -> b i j', q, k) * self.scale
        attn = sim.softmax(dim=-1)
        
        out = torch.einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)

# 在 UNet 的 forward 中，首先对条件图像编码
# self.condition_encoder = ... # 可以是一个小型 CNN
# lr_context = self.condition_encoder(x_in['SR'])

# 在 ResnetBlocWithAttn 中加入交叉注意力
# (这需要对模块进行较大修改，此处为伪代码)
# def forward(self, x, time_emb, context=None):
#     x = self.res_block(x, time_emb)
#     if self.with_attn:
#         x = self.ca(x)
#         x = self.sa(x)
#     if context is not None:
#         # 将 2D 特征转换为 1D序列
#         b, c, h, w = x.shape
#         x = rearrange(x, 'b c h w -> b (h w) c')
#         x = self.cross_attn(x, context)
#         x = rearrange(x, 'b (h w) c -> b c h w', h=h)
#     return x
```

#### 6. 更高效的 U-Net 模块 (NAFNet-style Blocks)

*   **解决的问题**: 现有的 `ResnetBlock` 使用 `GroupNorm` 和 `Swish`，虽然有效，但可能不是最高效的。NAFNet 提出了 `LayerNorm` 和 `SimpleGate` 的组合，在去噪等任务上表现出色，计算成本更低。
*   **解决方法**: 替换 `ResnetBlock` 中的核心组件。
*   **改进的主要部分示例代码 (在 `unet.py` 中)**:

```python
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, dim, dim_out, noise_level_emb_dim=None, norm_groups=32):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.conv1 = nn.Conv2d(dim, dim_out * 2, 1)
        self.gate = SimpleGate()
        self.conv2 = nn.Conv2d(dim_out, dim_out, 1)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()
        
        # 融入时间信息
        self.noise_func = nn.Sequential(
            nn.SiLU(),
            nn.Linear(noise_level_emb_dim, dim_out)
        )

    def forward(self, x, time_emb):
        res = self.res_conv(x)
        x = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) # LayerNorm on channels
        x = self.conv1(x)
        x = self.gate(x)
        
        # 添加时间嵌入
        time_encoding = self.noise_func(time_emb).unsqueeze(-1).unsqueeze(-1)
        x = x + time_encoding

        x = self.conv2(x)
        return x + res

# 在 UNet 的定义中用 NAFBlock 替换 ResnetBlocWithAttn
```

#### 7. 学习扩散过程的方差 (Learned Variance)

*   **解决的问题**: DDPM/DDIM 的反向过程方差是固定的超参数。论文 "Improved Denoising Diffusion Probabilistic Models" 指出，学习这个方差可以提高对数似然，并可能改善样本质量。
*   **解决方法**: 修改 U-Net 的输出通道数，使其同时预测噪声 `epsilon` 和一个与方差相关的变量 `v`。然后修改采样和损失函数来利用这个学习到的方差。
*   **改进的主要部分示例代码**:

```python
# 在 UNet 中, out_channel 变为原来的2倍
# self.final_conv = Block(pre_channel, out_channel * 2, ...)

# 在 diffusion.py 的 p_mean_variance 中
def p_mean_variance(self, x, t, clip_denoised: bool, condition_x=None):
    # ...
    # U-Net 输出两个部分
    model_output = self.denoise_fn(torch.cat([condition_x, x], dim=1), noise_level)
    noise_pred, v = model_output.chunk(2, dim=1)

    x_recon = self.predict_start_from_noise(x, t=t, noise=noise_pred)
    # ...
    
    # 从 v 计算 learned_log_variance
    # "Improved DDPM"中的实现
    log_beta_t = torch.log(self.betas[t])
    log_posterior_variance = self.posterior_log_variance_clipped[t]
    # v 的范围在 [-1, 1] 之间
    v = v.clamp(-1, 1)
    # 将 v 映射到方差空间
    learned_log_variance = (v + 1) / 2 * (log_beta_t - log_posterior_variance) + log_posterior_variance
    
    return model_mean, learned_log_variance # 返回学习到的方差
```

#### 8. 引入频域损失 (Frequency Domain Loss)

*   **解决的问题**: L1/L2 损失在像素空间操作，对高频和低频分量的权重相同。超分辨率任务的关键是恢复高频细节。在频域（傅里叶变换后）施加损失可以更直接地监督高频信息的生成。
*   **解决方法**: 将生成图像和真实图像转换到频域，并计算它们频谱（通常是幅度谱）的 L1 或 L2 损失。
*   **改进的主要部分示例代码**:

```python
# 在 p_losses 中添加
def fft_loss(pred, target):
    pred_fft = torch.fft.rfft2(pred, norm='ortho')
    target_fft = torch.fft.rfft2(target, norm='ortho')
    # 计算幅度谱的L1损失
    return F.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))

# ...
# total_loss = l1_loss + 0.8 * perceptual_loss + 0.1 * fft_loss(img_pred, img_gt)
```

#### 9. 在低分辨率特征图上使用自注意力

*   **解决的问题**: 卷积操作本质上是局部的。对于图像中的长距离依赖关系（例如，远处的相似纹理），标准卷积 U-Net 可能无法有效建模。
*   **解决方法**: 在 U-Net 的最深层（瓶颈处，分辨率最低），特征图尺寸较小，此时计算自注意力的成本较低。在此处插入标准的自注意力模块。您的代码中已经有了 `SelfAttention` 类，可以直接使用。
*   **改进的主要部分示例代码 (在 `unet.py` 的 `UNet` 类中)**:

```python
# 您的代码中已经有一个 SelfAttention 模块了
# class SelfAttention(nn.Module): ...

# 在 UNet 的 __init__ 中，修改 mid 部分
self.mid = nn.ModuleList([
    ResnetBlocWithAttn(pre_channel, pre_channel, ..., with_attn=False), # 原有
    SelfAttention(pre_channel, n_head=4), # <--- 在这里添加
    ResnetBlocWithAttn(pre_channel, pre_channel, ..., with_attn=False)  # 原有
])

# UNet 的 forward 保持不变，它会按顺序调用 self.mid 中的模块
# for layer in self.mid:
#     if isinstance(layer, ResnetBlocWithAttn):
#         x = layer(x, t)
#     else: # for SelfAttention
#         x = layer(x)
```