# 计算图像质量评估指标：DISTS, CLIPIQA, NIQE, MUSIQ, MANIQA, FID, PSNR, SSIM, MSE, LPIPS, ERGAS
# 使用 pyiqa 库

import argparse
import os
import glob
import shutil
from tqdm import tqdm
import torch
import numpy as np
from PIL import Image
import pyiqa
from pytorch_fid import fid_score

# 全参考指标列表（需要HR图像）
FULL_REF_METRICS = ['dists', 'psnr', 'ssim', 'mse', 'lpips', 'ergas']


def calculate_ergas(sr_img, hr_img, scale=4):
    """
    计算 ERGAS (Erreur Relative Globale Adimensionnelle de Synthèse)
    用于评估遥感图像质量
    
    Args:
        sr_img: SR图像 tensor [1, C, H, W]
        hr_img: HR图像 tensor [1, C, H, W]
        scale: 下采样比例
    
    Returns:
        ERGAS 值 (越低越好)
    """
    sr = sr_img.squeeze().cpu().numpy()  # [C, H, W]
    hr = hr_img.squeeze().cpu().numpy()  # [C, H, W]
    
    n_bands = sr.shape[0]
    ergas_sum = 0
    
    for i in range(n_bands):
        sr_band = sr[i]
        hr_band = hr[i]
        
        # 计算 RMSE
        rmse = np.sqrt(np.mean((sr_band - hr_band) ** 2))
        # 计算 HR 均值
        mean_hr = np.mean(hr_band)
        
        if mean_hr > 0:
            ergas_sum += (rmse / mean_hr) ** 2
    
    ergas = 100 / scale * np.sqrt(ergas_sum / n_bands)
    return ergas


def load_image(img_path):
    """加载图像并转换为tensor"""
    img = Image.open(img_path).convert('RGB')
    img = np.array(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img


def evaluate_folder(sr_folder, hr_folder=None, device='cuda', metrics=None, output_file=None, scale=4):
    """
    评估SR图像的质量指标
    
    Args:
        sr_folder: SR结果图像文件夹
        hr_folder: HR参考图像文件夹（用于全参考指标如DISTS、FID、PSNR、SSIM等）
        device: 计算设备
        metrics: 要计算的指标列表
        output_file: 输出结果文件路径，默认保存到 sr_folder/iqa_results.txt
        scale: 超分辨率倍数（用于ERGAS计算）
    """
    if metrics is None:
        metrics = ['dists', 'clipiqa', 'niqe', 'musiq', 'maniqa', 'fid']
    
    # 分离FID和ERGAS（需要单独处理）和其他指标
    calc_fid = 'fid' in [m.lower() for m in metrics]
    calc_ergas = 'ergas' in [m.lower() for m in metrics]
    other_metrics = [m for m in metrics if m.lower() not in ['fid', 'ergas']]
    
    # 初始化评估器
    print("正在加载评估模型...")
    iqa_metrics = {}
    for metric in other_metrics:
        try:
            print(f"  加载 {metric.upper()}...")
            iqa_metrics[metric] = pyiqa.create_metric(metric, device=device)
        except Exception as e:
            print(f"  警告：无法加载 {metric}: {e}")
    
    # ERGAS 不需要加载模型，但需要记录
    if calc_ergas:
        print(f"  ERGAS 将使用自定义计算 (scale={scale})")
    
    # 获取SR图像列表
    sr_images = sorted(glob.glob(os.path.join(sr_folder, '*.png')) + 
                       glob.glob(os.path.join(sr_folder, '*.tif')) +
                       glob.glob(os.path.join(sr_folder, '*.jpg')))
    # 跳过 _plot.png 文件
    sr_images = [img for img in sr_images if not img.endswith('_plot.png')]
    
    if not sr_images:
        print(f"错误：在 {sr_folder} 中没有找到图像文件")
        return
    
    print(f"\n找到 {len(sr_images)} 张SR图像")
    
    # 获取HR图像（如果提供）
    hr_images = None
    if hr_folder and os.path.exists(hr_folder):
        hr_images = sorted(glob.glob(os.path.join(hr_folder, '*.png')) + 
                          glob.glob(os.path.join(hr_folder, '*.tif')) +
                          glob.glob(os.path.join(hr_folder, '*.jpg')))
        print(f"找到 {len(hr_images)} 张HR参考图像")
    
    # 存储结果
    results = {metric: [] for metric in iqa_metrics.keys()}
    
    # 评估每张图像
    print("\n开始评估...")
    for i, sr_path in enumerate(tqdm(sr_images)):
        sr_img = load_image(sr_path).to(device)
        
        # 获取对应的HR图像（如果有）
        hr_img = None
        if hr_images and hr_folder:
            # 尝试匹配文件名
            sr_name = os.path.basename(sr_path)
            # SR格式: 0_1000_sr.tif -> 提取索引 1000
            # HR格式: Potsdam_Test_1000.tif 或 Toronto_Test_1000.tif
            import re
            match = re.search(r'_(\d+)_sr\.', sr_name)
            if match:
                idx = match.group(1)
                # 查找匹配的HR文件
                for hr_path in hr_images:
                    hr_name = os.path.basename(hr_path)
                    if f'_{idx}.' in hr_name or hr_name.endswith(f'_{idx}.tif'):
                        hr_img = load_image(hr_path).to(device)
                        break
            else:
                # 回退到简单的名称匹配
                base_name = sr_name.replace('_sr.tif', '.tif').replace('_sr.png', '.png')
                hr_path = os.path.join(hr_folder, base_name)
                if os.path.exists(hr_path):
                    hr_img = load_image(hr_path).to(device)
        
        for metric, evaluator in iqa_metrics.items():
            try:
                # 判断是全参考还是无参考指标
                if metric.lower() in FULL_REF_METRICS:
                    # 全参考指标，需要HR图像
                    if hr_img is not None:
                        score = evaluator(sr_img, hr_img).item()
                    else:
                        score = float('nan')
                else:
                    # 无参考指标
                    score = evaluator(sr_img).item()
                results[metric].append(score)
            except Exception as e:
                print(f"计算 {metric} 出错 ({sr_name}): {e}")
                results[metric].append(float('nan'))
        
        # 计算 ERGAS
        if calc_ergas:
            if hr_img is not None:
                ergas_score = calculate_ergas(sr_img, hr_img, scale=scale)
                if 'ergas' not in results:
                    results['ergas'] = []
                results['ergas'].append(ergas_score)
            else:
                if 'ergas' not in results:
                    results['ergas'] = []
                results['ergas'].append(float('nan'))
        
        # 清理GPU内存
        del sr_img
        if hr_img is not None:
            del hr_img
        if i % 10 == 0:
            torch.cuda.empty_cache()
    
    # 计算FID指标（需要整个文件夹）
    fid_value = None
    if calc_fid and hr_folder and os.path.exists(hr_folder):
        print("\n计算 FID 指标...")
        try:
            # 创建临时文件夹存放SR图像的符号链接
            temp_sr_folder = sr_folder + "_fid_temp"
            os.makedirs(temp_sr_folder, exist_ok=True)
            
            # 只链接SR图像
            for sr_path in sr_images:
                src_file = sr_path
                dst_file = os.path.join(temp_sr_folder, os.path.basename(sr_path))
                if not os.path.exists(dst_file):
                    os.symlink(os.path.abspath(src_file), dst_file)
            
            # 计算FID
            fid_value = fid_score.calculate_fid_given_paths(
                [temp_sr_folder, hr_folder],
                batch_size=1,
                device=device,
                dims=2048
            )
            
            # 清理临时文件夹
            shutil.rmtree(temp_sr_folder, ignore_errors=True)
            
            print(f"  FID: {fid_value:.4f}")
        except Exception as e:
            print(f"  警告：计算 FID 出错: {e}")
    
    # 计算并打印统计结果
    print("\n" + "=" * 60)
    print("评估结果汇总")
    print("=" * 60)
    print(f"图像数量: {len(sr_images)}")
    print(f"SR路径: {sr_folder}")
    if hr_folder:
        print(f"HR路径: {hr_folder}")
    print("-" * 60)
    
    summary = {}
    for metric, scores in results.items():
        valid_scores = [s for s in scores if not np.isnan(s)]
        if valid_scores:
            mean_score = np.mean(valid_scores)
            std_score = np.std(valid_scores)
            summary[metric] = {'mean': mean_score, 'std': std_score}
            
            # 判断指标方向
            lower_better = metric.lower() in ['dists', 'niqe', 'lpips', 'mse', 'ergas', 'fid']
            direction = "↓" if lower_better else "↑"
            
            print(f"{metric.upper():12s}: {mean_score:.4f} ± {std_score:.4f} {direction}")
        else:
            print(f"{metric.upper():12s}: N/A (无有效分数)")
    
    # 打印FID结果
    if fid_value is not None:
        summary['fid'] = {'mean': fid_value, 'std': 0}
        print(f"{'FID':12s}: {fid_value:.4f} ↓")
    elif calc_fid:
        print(f"{'FID':12s}: N/A (需要HR参考图像)")
    
    print("=" * 60)
    
    # 保存详细结果到文件
    if output_file:
        result_file = output_file
        # 确保输出目录存在
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
    else:
        result_file = os.path.join(sr_folder, 'iqa_results.txt')
    with open(result_file, 'w') as f:
        f.write("图像质量评估结果\n")
        f.write("=" * 60 + "\n")
        f.write(f"SR路径: {sr_folder}\n")
        if hr_folder:
            f.write(f"HR路径: {hr_folder}\n")
        f.write(f"图像数量: {len(sr_images)}\n")
        f.write("-" * 60 + "\n")
        
        # 汇总统计
        f.write("\n汇总统计:\n")
        for metric, scores in results.items():
            valid_scores = [s for s in scores if not np.isnan(s)]
            if valid_scores:
                mean_score = np.mean(valid_scores)
                std_score = np.std(valid_scores)
                lower_better = metric.lower() in ['dists', 'niqe', 'lpips', 'mse', 'ergas', 'fid']
                direction = "↓" if lower_better else "↑"
                f.write(f"{metric.upper():12s}: {mean_score:.4f} ± {std_score:.4f} {direction}\n")
        
        # FID结果
        if fid_value is not None:
            f.write(f"{'FID':12s}: {fid_value:.4f} ↓\n")
        
        # 详细分数
        f.write("\n" + "-" * 60 + "\n")
        f.write("\n每张图像的详细分数:\n")
        header = "Image" + " " * 30
        for metric in results.keys():
            header += f"{metric.upper():>12s}"
        f.write(header + "\n")
        
        for i, sr_path in enumerate(sr_images):
            line = f"{os.path.basename(sr_path):35s}"
            for metric in results.keys():
                score = results[metric][i]
                if np.isnan(score):
                    line += f"{'N/A':>12s}"
                else:
                    line += f"{score:>12.4f}"
            f.write(line + "\n")
    
    print(f"\n详细结果已保存至: {result_file}")
    
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='图像质量评估')
    parser.add_argument('--sr_folder', type=str, required=True, 
                        help='SR结果图像文件夹路径')
    parser.add_argument('--hr_folder', type=str, default=None,
                        help='HR参考图像文件夹路径（可选，用于DISTS、FID等全参考指标）')
    parser.add_argument('--device', type=str, default='cuda',
                        help='计算设备 (cuda/cpu)')
    parser.add_argument('--metrics', type=str, nargs='+', 
                        default=['dists', 'clipiqa', 'niqe', 'musiq', 'maniqa', 'fid'],
                        help='要计算的指标列表（支持: dists, clipiqa, niqe, musiq, maniqa, fid, psnr, ssim, mse, lpips, ergas）')
    parser.add_argument('--output', type=str, default=None,
                        help='输出结果文件路径（默认保存到 sr_folder/iqa_results.txt）')
    parser.add_argument('--scale', type=int, default=4,
                        help='超分辨率倍数（用于ERGAS计算，默认4）')
    
    args = parser.parse_args()
    
    evaluate_folder(
        sr_folder=args.sr_folder,
        hr_folder=args.hr_folder,
        device=args.device,
        metrics=args.metrics,
        output_file=args.output,
        scale=args.scale
    )
