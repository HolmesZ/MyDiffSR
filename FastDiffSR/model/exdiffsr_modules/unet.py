"""
ExDiffSR UNet - 融合RSSB (MambaIR) 和 HAT模块的超分辨率扩散模型
基于mydiffsr模型，在Decoder中添加HAT混合注意力Transformer模块以增强纹理恢复能力
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from inspect import isfunction
from einops import rearrange, repeat

try:
    from timm.models.layers import DropPath
except Exception:
    class DropPath(nn.Module):
        def __init__(self, drop_prob=0.0):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.drop_prob == 0. or not self.training:
                return x
            keep_prob = 1 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
            random_tensor.floor_()
            output = x.div(keep_prob) * random_tensor
            return output

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    selective_scan_fn = None


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def to_2tuple(x):
    if isinstance(x, (list, tuple)):
        return x
    return (x, x)


# ======================= 基础模块 =======================

class PositionalEncoding(nn.Module):
    """时间步位置编码"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    """特征级仿射变换，用于将时间步嵌入注入特征"""
    def __init__(self, in_channels, out_channels, use_affine_level=False):
        super(FeatureWiseAffine, self).__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels * (1 + self.use_affine_level))
        )

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.noise_func(noise_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        else:
            x = x + self.noise_func(noise_embed).view(batch, -1, 1, 1)
        return x


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1)
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, noise_level_emb_dim=None, dropout=0, use_affine_level=False, norm_groups=32):
        super().__init__()
        self.noise_func = FeatureWiseAffine(noise_level_emb_dim, dim_out, use_affine_level)
        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


# ======================= RSSB模块 (MambaIR) =======================

class ChannelAttention(nn.Module):
    """通道注意力模块"""
    def __init__(self, num_feat, squeeze_factor=16):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attention(x)


class CAB(nn.Module):
    """卷积注意力块 (Channel Attention Block)"""
    def __init__(self, num_feat, compress_ratio=3, squeeze_factor=30):
        super().__init__()
        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
            ChannelAttention(num_feat, squeeze_factor)
        )

    def forward(self, x):
        return self.cab(x)


class SS2D(nn.Module):
    """2D选择性状态空间模型 (Selective Structured State Space Model)"""
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2.0,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.0,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs
    ):
        if selective_scan_fn is None:
            raise RuntimeError('mamba_ssm is required for SS2D. Please install mamba_ssm and causal-conv1d.')
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.selective_scan = selective_scan_fn

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x):
        b, c, h, w = x.shape
        l = h * w
        k = 4
        x_hwwh = torch.stack(
            [x.view(b, -1, l), torch.transpose(x, dim0=2, dim1=3).contiguous().view(b, -1, l)],
            dim=1
        ).view(b, 2, -1, l)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(b, k, -1, l), self.x_proj_weight)
        dts, bs, cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(b, k, -1, l), self.dt_projs_weight)
        xs = xs.float().view(b, -1, l)
        dts = dts.contiguous().float().view(b, -1, l)
        bs = bs.float().view(b, k, -1, l)
        cs = cs.float().view(b, k, -1, l)
        ds = self.Ds.float().view(-1)
        a_s = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts,
            a_s, bs, cs, ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False
        ).view(b, k, -1, l)
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(b, 2, -1, l)
        wh_y = torch.transpose(out_y[:, 1].view(b, -1, w, h), dim0=2, dim1=3).contiguous().view(b, -1, l)
        invwh_y = torch.transpose(inv_y[:, 1].view(b, -1, w, h), dim0=2, dim1=3).contiguous().view(b, -1, l)
        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x, **kwargs):
        b, h, w, c = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(b, h, w, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class RSSB(nn.Module):
    """残差状态空间块 (Residual State Space Block) - 来自MambaIR"""
    def __init__(
        self,
        dim,
        dim_out,
        noise_level_emb_dim=None,
        drop_path=0.0,
        d_state=16,
        d_conv=3,
        expand=2.0,
        norm_groups=32
    ):
        super().__init__()
        self.in_proj = nn.Conv2d(dim, dim_out, kernel_size=1) if dim != dim_out else nn.Identity()
        if noise_level_emb_dim is None:
            self.noise_func = None
        else:
            self.noise_func = FeatureWiseAffine(noise_level_emb_dim, dim_out, use_affine_level=False)
        self.ln_1 = nn.LayerNorm(dim_out)
        self.self_attention = SS2D(d_model=dim_out, d_state=d_state, d_conv=d_conv, expand=expand, dropout=0.0)
        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(torch.ones(dim_out))
        self.conv_blk = CAB(dim_out)
        self.ln_2 = nn.LayerNorm(dim_out)
        self.skip_scale2 = nn.Parameter(torch.ones(dim_out))

    def forward(self, x, time_emb):
        x = self.in_proj(x)
        if self.noise_func is not None and time_emb is not None:
            x = self.noise_func(x, time_emb)
        b, c, h, w = x.shape
        x_in = x.permute(0, 2, 3, 1).contiguous()
        x_norm = self.ln_1(x_in)
        x_attn = x_in * self.skip_scale + self.drop_path(self.self_attention(x_norm))
        x_conv = self.ln_2(x_attn).permute(0, 3, 1, 2).contiguous()
        x_attn = x_attn * self.skip_scale2 + self.conv_blk(x_conv).permute(0, 2, 3, 1).contiguous()
        return x_attn.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()


# ======================= HAT模块 (Hybrid Attention Transformer) =======================

class Mlp(nn.Module):
    """MLP模块"""
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """将特征图划分为窗口"""
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows


def window_reverse(windows, window_size, h, w):
    """将窗口合并回特征图"""
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class WindowAttention(nn.Module):
    """窗口自注意力模块"""
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # 相对位置偏置表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        # 计算相对位置索引
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class HAB(nn.Module):
    """混合注意力块 (Hybrid Attention Block) - 适配UNet的版本"""
    def __init__(
        self,
        dim,
        num_heads,
        window_size=8,
        shift_size=0,
        compress_ratio=3,
        squeeze_factor=30,
        conv_scale=0.01,
        mlp_ratio=4.,
        qkv_bias=True,
        qk_scale=None,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop
        )

        self.conv_scale = conv_scale
        self.conv_block = CAB(num_feat=dim, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 格式的输入
        Returns:
            (B, C, H, W) 格式的输出
        """
        b, c, h, w = x.shape
        
        # 确保尺寸能被window_size整除
        pad_l = pad_t = 0
        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        x = F.pad(x, (pad_l, pad_r, pad_t, pad_b))
        _, _, hp, wp = x.shape

        # 转换为 (B, H, W, C) 格式
        x = x.permute(0, 2, 3, 1).contiguous()
        
        shortcut = x
        x_norm = self.norm1(x)

        # Conv分支
        conv_x = self.conv_block(x_norm.permute(0, 3, 1, 2).contiguous())
        conv_x = conv_x.permute(0, 2, 3, 1).contiguous()

        # 窗口自注意力
        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x_norm, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            # 计算attention mask
            attn_mask = self._calculate_mask(hp, wp, x.device)
        else:
            shifted_x = x_norm
            attn_mask = None

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, hp, wp)

        # reverse cyclic shift
        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x

        # FFN
        x = shortcut + self.drop_path(attn_x) + conv_x * self.conv_scale
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        # 转换回 (B, C, H, W) 格式
        x = x.permute(0, 3, 1, 2).contiguous()

        # 移除padding
        if pad_r > 0 or pad_b > 0:
            x = x[:, :, :h, :w].contiguous()

        return x

    def _calculate_mask(self, h, w, device):
        """计算SW-MSA的注意力掩码"""
        img_mask = torch.zeros((1, h, w, 1), device=device)
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask


class HABGroup(nn.Module):
    """HAB组 - 包含多个HAB块，用于UNet的Decoder"""
    def __init__(
        self,
        dim,
        dim_out,
        noise_level_emb_dim=None,
        num_heads=4,
        window_size=8,
        depth=2,
        mlp_ratio=4.,
        qkv_bias=True,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        norm_groups=32
    ):
        super().__init__()
        self.in_proj = nn.Conv2d(dim, dim_out, kernel_size=1) if dim != dim_out else nn.Identity()
        
        if noise_level_emb_dim is not None:
            self.noise_func = FeatureWiseAffine(noise_level_emb_dim, dim_out, use_affine_level=False)
        else:
            self.noise_func = None

        # 构建HAB块
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(
                HAB(
                    dim=dim_out,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path
                )
            )

        # 残差连接的卷积
        self.conv = nn.Conv2d(dim_out, dim_out, 3, 1, 1)
        self.norm = nn.GroupNorm(norm_groups, dim_out)

    def forward(self, x, time_emb):
        x = self.in_proj(x)
        if self.noise_func is not None and time_emb is not None:
            x = self.noise_func(x, time_emb)
        
        shortcut = x
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(self.conv(x) + shortcut)
        return x


# ======================= 通道注意力和空间注意力 =======================

class CLAM(nn.Module):
    """通道级注意力模块"""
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
    """空间级注意力模块"""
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


# ======================= 带注意力的Block封装 =======================

class ResnetBlocWithAttn(nn.Module):
    """带注意力的ResNet块"""
    def __init__(self, dim, dim_out, *, noise_level_emb_dim=None, norm_groups=32, dropout=0, with_attn=False):
        super().__init__()
        self.with_attn = with_attn
        self.res_block = ResnetBlock(dim, dim_out, noise_level_emb_dim, norm_groups=norm_groups, dropout=dropout)
        if with_attn:
            self.ca = CLAM(dim_out, pool_mode='Avg|Max')
            self.sa = SLAM(kernel_size=7, pool_mode='Avg|Max')

    def forward(self, x, time_emb):
        x = self.res_block(x, time_emb)
        if self.with_attn:
            x = self.ca(x)
            x = self.sa(x)
        return x


class RSSBBlocWithAttn(nn.Module):
    """带注意力的RSSB块"""
    def __init__(
        self,
        dim,
        dim_out,
        *,
        noise_level_emb_dim=None,
        norm_groups=32,
        dropout=0,
        with_attn=False,
        d_state=16,
        d_conv=3,
        expand=2.0,
        drop_path=0.0
    ):
        super().__init__()
        self.with_attn = with_attn
        self.rssb = RSSB(
            dim,
            dim_out,
            noise_level_emb_dim=noise_level_emb_dim,
            norm_groups=norm_groups,
            drop_path=drop_path,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )
        if with_attn:
            self.ca = CLAM(dim_out, pool_mode='Avg|Max')
            self.sa = SLAM(kernel_size=7, pool_mode='Avg|Max')

    def forward(self, x, time_emb):
        x = self.rssb(x, time_emb)
        if self.with_attn:
            x = self.ca(x)
            x = self.sa(x)
        return x


class HABBlocWithAttn(nn.Module):
    """带注意力的HAB块 - 用于Decoder"""
    def __init__(
        self,
        dim,
        dim_out,
        *,
        noise_level_emb_dim=None,
        norm_groups=32,
        dropout=0,
        with_attn=False,
        num_heads=4,
        window_size=8,
        hab_depth=2,
        mlp_ratio=4.,
        drop_path=0.0
    ):
        super().__init__()
        self.with_attn = with_attn
        self.hab_group = HABGroup(
            dim=dim,
            dim_out=dim_out,
            noise_level_emb_dim=noise_level_emb_dim,
            num_heads=num_heads,
            window_size=window_size,
            depth=hab_depth,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
            norm_groups=norm_groups
        )
        if with_attn:
            self.ca = CLAM(dim_out, pool_mode='Avg|Max')
            self.sa = SLAM(kernel_size=7, pool_mode='Avg|Max')

    def forward(self, x, time_emb):
        x = self.hab_group(x, time_emb)
        if self.with_attn:
            x = self.ca(x)
            x = self.sa(x)
        return x


# ======================= UNet主网络 =======================

class UNet(nn.Module):
    """
    ExDiffSR UNet - 融合RSSB (MambaIR) 和 HAT模块
    - Encoder: 使用RSSB进行全局依赖建模 (在低分辨率层)
    - Bottleneck: 使用RSSB进行深度特征处理
    - Decoder: 使用HAT进行高质量纹理恢复
    """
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
        image_size=256,
        # RSSB (MambaIR) 参数
        use_rssb=True,
        rssb_res=64,
        rssb_in_down=True,
        rssb_in_mid=True,
        mamba_d_state=16,
        mamba_d_conv=3,
        mamba_expand=2,
        rssb_drop_path=0.0,
        # HAT 参数
        use_hat=True,
        hat_res=128,
        hat_in_up=True,
        hat_num_heads=4,
        hat_window_size=8,
        hab_depth=2,
        hat_mlp_ratio=4.,
        hat_drop_path=0.0
    ):
        super().__init__()

        # 时间步嵌入
        if with_noise_level_emb:
            noise_level_channel = inner_channel
            self.noise_level_mlp = nn.Sequential(
                PositionalEncoding(inner_channel),
                nn.Linear(inner_channel, inner_channel * 4),
                Swish(),
                nn.Linear(inner_channel * 4, inner_channel)
            )
        else:
            noise_level_channel = None
            self.noise_level_mlp = None

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = image_size

        # ==================== Encoder ====================
        downs = [nn.Conv2d(in_channel, inner_channel, kernel_size=3, padding=1)]
        for ind in range(num_mults):
            is_last = (ind == num_mults - 1)
            use_attn = False
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks):
                # 在低分辨率层使用RSSB
                use_rssb_stage = use_rssb and rssb_in_down and (now_res <= rssb_res)
                block_cls = RSSBBlocWithAttn if use_rssb_stage else ResnetBlocWithAttn
                block_kwargs = {
                    'noise_level_emb_dim': noise_level_channel,
                    'norm_groups': norm_groups,
                    'dropout': dropout,
                    'with_attn': use_attn
                }
                if use_rssb_stage:
                    block_kwargs.update({
                        'd_state': mamba_d_state,
                        'd_conv': mamba_d_conv,
                        'expand': mamba_expand,
                        'drop_path': rssb_drop_path
                    })
                downs.append(block_cls(pre_channel, channel_mult, **block_kwargs))
                feat_channels.append(channel_mult)
                pre_channel = channel_mult
            if not is_last:
                downs.append(Downsample(pre_channel))
                feat_channels.append(pre_channel)
                now_res = now_res // 2
        self.downs = nn.ModuleList(downs)

        # ==================== Bottleneck ====================
        mid_block_cls = RSSBBlocWithAttn if (use_rssb and rssb_in_mid) else ResnetBlocWithAttn
        mid_block_kwargs = {
            'noise_level_emb_dim': noise_level_channel,
            'norm_groups': norm_groups,
            'dropout': dropout
        }
        if use_rssb and rssb_in_mid:
            mid_block_kwargs.update({
                'd_state': mamba_d_state,
                'd_conv': mamba_d_conv,
                'expand': mamba_expand,
                'drop_path': rssb_drop_path
            })

        self.mid = nn.ModuleList([
            mid_block_cls(pre_channel, pre_channel, with_attn=True, **mid_block_kwargs),
            mid_block_cls(pre_channel, pre_channel, with_attn=False, **mid_block_kwargs)
        ])

        # ==================== Decoder ====================
        ups = []
        for ind in reversed(range(num_mults)):
            is_last = (ind < 1)
            use_attn = False
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks + 1):
                # 在高分辨率层使用HAT增强纹理恢复
                use_hat_stage = use_hat and hat_in_up and (now_res >= hat_res)
                if use_hat_stage:
                    block_cls = HABBlocWithAttn
                    block_kwargs = {
                        'noise_level_emb_dim': noise_level_channel,
                        'norm_groups': norm_groups,
                        'dropout': dropout,
                        'with_attn': use_attn,
                        'num_heads': hat_num_heads,
                        'window_size': hat_window_size,
                        'hab_depth': hab_depth,
                        'mlp_ratio': hat_mlp_ratio,
                        'drop_path': hat_drop_path
                    }
                else:
                    block_cls = ResnetBlocWithAttn
                    block_kwargs = {
                        'noise_level_emb_dim': noise_level_channel,
                        'norm_groups': norm_groups,
                        'dropout': dropout,
                        'with_attn': use_attn
                    }
                ups.append(block_cls(pre_channel + feat_channels.pop(), channel_mult, **block_kwargs))
                pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res = now_res * 2

        self.ups = nn.ModuleList(ups)

        # ==================== 输出层 ====================
        self.final_conv = Block(pre_channel, default(out_channel, in_channel), groups=norm_groups)

    def forward(self, x, time):
        t = self.noise_level_mlp(time) if exists(self.noise_level_mlp) else None

        block_types = (ResnetBlocWithAttn, RSSBBlocWithAttn, HABBlocWithAttn)

        # Encoder
        feats = []
        for layer in self.downs:
            if isinstance(layer, block_types):
                x = layer(x, t)
            else:
                x = layer(x)
            feats.append(x)

        # Bottleneck
        for layer in self.mid:
            if isinstance(layer, block_types):
                x = layer(x, t)
            else:
                x = layer(x)

        # Decoder
        for layer in self.ups:
            if isinstance(layer, block_types):
                x = layer(torch.cat((x, feats.pop()), dim=1), t)
            else:
                x = layer(x)

        return self.final_conv(x)
