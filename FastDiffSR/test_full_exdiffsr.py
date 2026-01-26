"""完整测试ExDiffSR模型"""
import torch
from model.exdiffsr_modules import unet, diffusion

# 检查CUDA
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

print('创建带RSSB+HAT的完整ExDiffSR模型...')
model = unet.UNet(
    in_channel=6,
    out_channel=3,
    inner_channel=64,
    norm_groups=32,
    channel_mults=(1, 2, 4, 4),
    attn_res=(8,),
    res_blocks=2,
    dropout=0.0,
    image_size=256,
    use_rssb=True,
    rssb_res=64,
    rssb_in_down=True,
    rssb_in_mid=True,
    mamba_d_state=16,
    mamba_d_conv=3,
    mamba_expand=2,
    use_hat=True,
    hat_res=128,
    hat_in_up=True,
    hat_num_heads=4,
    hat_window_size=8,
    hab_depth=2
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f'总参数量: {total_params/1e6:.2f}M')

# 创建扩散模型
netG = diffusion.GaussianDiffusion(
    denoise_fn=model,
    image_size=256,
    channels=3,
    loss_type='l1',
    conditional=True,
    schedule_opt=None,
    scale=4
)

# 设置noise schedule
schedule_opt = {
    'schedule': 'linear_cosine',
    'n_timestep': 20,
    'linear_start': 1e-6,
    'linear_end': 1e-2
}
netG.set_new_noise_schedule(schedule_opt, device=device)
netG.set_loss(device=device)

print(f'时间步数: {netG.num_timesteps}')
print('ExDiffSR模型创建完成!')

# 测试前向传播
print('\n测试前向传播...')
model.eval()
with torch.no_grad():
    x = torch.randn(1, 6, 256, 256).to(device)
    t = torch.randn(1, 1).to(device)
    output = model(x, t)
    print(f'输入形状: {x.shape}')
    print(f'输出形状: {output.shape}')
    print('前向传播成功!')
