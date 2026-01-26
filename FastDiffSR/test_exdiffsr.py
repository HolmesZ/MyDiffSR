"""
ExDiffSR 模型验证脚本
用于测试模型能否正常创建和前向传播
"""
import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn

def test_exdiffsr_model():
    """测试ExDiffSR模型的基本功能"""
    print("=" * 60)
    print("ExDiffSR 模型验证测试")
    print("=" * 60)
    
    # 测试1: 导入模块
    print("\n[1/5] 测试模块导入...")
    try:
        from model.exdiffsr_modules import unet, diffusion
        print("    ✓ 成功导入 exdiffsr_modules")
    except Exception as e:
        print(f"    ✗ 导入失败: {e}")
        return False
    
    # 测试2: 创建UNet (不使用RSSB以避免mamba依赖)
    print("\n[2/5] 测试UNet创建 (仅HAT模式)...")
    try:
        model = unet.UNet(
            in_channel=6,
            out_channel=3,
            inner_channel=32,
            norm_groups=32,
            channel_mults=(1, 2, 4, 4),
            attn_res=(8,),
            res_blocks=2,
            dropout=0.0,
            image_size=128,
            use_rssb=False,  # 禁用RSSB避免mamba依赖
            use_hat=True,
            hat_res=64,
            hat_in_up=True,
            hat_num_heads=4,
            hat_window_size=8,
            hab_depth=2
        )
        print(f"    ✓ UNet创建成功")
        
        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"    总参数量: {total_params/1e6:.2f}M")
        print(f"    可训练参数量: {trainable_params/1e6:.2f}M")
    except Exception as e:
        print(f"    ✗ UNet创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试3: 前向传播
    print("\n[3/5] 测试前向传播...")
    try:
        model.eval()
        with torch.no_grad():
            # 创建模拟输入: [batch, in_channel, height, width]
            x = torch.randn(1, 6, 128, 128)
            # 时间嵌入: [batch, 1]
            t = torch.randn(1, 1)
            
            output = model(x, t)
            print(f"    输入形状: {x.shape}")
            print(f"    输出形状: {output.shape}")
            print(f"    ✓ 前向传播成功")
    except Exception as e:
        print(f"    ✗ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试4: 创建GaussianDiffusion
    print("\n[4/5] 测试GaussianDiffusion创建...")
    try:
        netG = diffusion.GaussianDiffusion(
            denoise_fn=model,
            image_size=128,
            channels=3,
            loss_type='l1',
            conditional=True,
            schedule_opt=None,
            scale=4
        )
        print(f"    ✓ GaussianDiffusion创建成功")
    except Exception as e:
        print(f"    ✗ GaussianDiffusion创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试5: 设置noise schedule
    print("\n[5/5] 测试噪声调度设置...")
    try:
        schedule_opt = {
            'schedule': 'linear_cosine',
            'n_timestep': 20,
            'linear_start': 1e-6,
            'linear_end': 1e-2
        }
        netG.set_new_noise_schedule(schedule_opt, device='cpu')
        netG.set_loss(device='cpu')
        print(f"    ✓ 噪声调度设置成功")
        print(f"    时间步数: {netG.num_timesteps}")
    except Exception as e:
        print(f"    ✗ 噪声调度设置失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("✓ 所有测试通过！ExDiffSR模型可以正常运行。")
    print("=" * 60)
    return True


def test_exdiffsr_with_rssb():
    """测试带RSSB (Mamba) 的ExDiffSR模型"""
    print("\n" + "=" * 60)
    print("ExDiffSR + RSSB (Mamba) 模式测试")
    print("=" * 60)
    
    try:
        from model.exdiffsr_modules import unet
        
        print("\n检查mamba_ssm库...")
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            print("    ✓ mamba_ssm库已安装")
            mamba_available = True
        except ImportError:
            print("    ✗ mamba_ssm库未安装，RSSB功能将不可用")
            print("    提示: 请使用 pip install mamba-ssm causal-conv1d 安装")
            mamba_available = False
            return False
        
        if mamba_available:
            print("\n创建带RSSB的UNet...")
            model = unet.UNet(
                in_channel=6,
                out_channel=3,
                inner_channel=32,
                norm_groups=32,
                channel_mults=(1, 2, 4, 4),
                attn_res=(8,),
                res_blocks=2,
                dropout=0.0,
                image_size=128,
                use_rssb=True,
                rssb_res=64,
                rssb_in_down=True,
                rssb_in_mid=True,
                mamba_d_state=16,
                mamba_d_conv=3,
                mamba_expand=2,
                use_hat=True,
                hat_res=64,
                hat_in_up=True,
                hat_num_heads=4,
                hat_window_size=8,
                hab_depth=2
            )
            
            total_params = sum(p.numel() for p in model.parameters())
            print(f"    ✓ 带RSSB的UNet创建成功")
            print(f"    总参数量: {total_params/1e6:.2f}M")
            
            # 测试前向传播
            model.eval()
            with torch.no_grad():
                x = torch.randn(1, 6, 128, 128)
                t = torch.randn(1, 1)
                output = model(x, t)
                print(f"    输入形状: {x.shape}")
                print(f"    输出形状: {output.shape}")
                print(f"    ✓ 前向传播成功")
            
            print("\n" + "=" * 60)
            print("✓ ExDiffSR + RSSB 模式测试通过！")
            print("=" * 60)
            return True
            
    except Exception as e:
        print(f"    ✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # 基础测试 (不需要mamba)
    success = test_exdiffsr_model()
    
    if success:
        # 可选: 测试完整功能 (需要mamba)
        print("\n是否测试RSSB (Mamba) 功能? 这需要安装mamba_ssm库。")
        test_exdiffsr_with_rssb()
