"""
DCGAN 动漫人物头像生成 - 潜在空间插值动画脚本

在两个随机潜在向量之间进行平滑插值，生成动画效果

使用方法:
    python interpolate.py --model outputs/checkpoints/generator_final.pth
    python interpolate.py --model outputs/checkpoints/generator_final.pth --num_frames 120
    python interpolate.py --model outputs/checkpoints/generator_final.pth --mode grid
"""

import argparse
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from PIL import Image

from models import Generator
from utils.visualization import (
    denormalize, 
    create_interpolation_frames,
    save_interpolation_gif
)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='DCGAN 潜在空间插值动画')
    
    # 模型参数
    parser.add_argument('--model', type=str, required=True,
                        help='生成器模型路径 (.pth文件)')
    parser.add_argument('--nz', type=int, default=100,
                        help='潜在向量维度 (default: 100)')
    parser.add_argument('--ngf', type=int, default=64,
                        help='生成器特征图基数 (default: 64)')
    parser.add_argument('--nc', type=int, default=3,
                        help='图像通道数 (default: 3)')
    
    # 插值参数
    parser.add_argument('--num_frames', type=int, default=60,
                        help='动画帧数 (default: 60)')
    parser.add_argument('--num_points', type=int, default=4,
                        help='插值点数量，用于循环动画 (default: 4)')
    parser.add_argument('--mode', type=str, default='single', choices=['single', 'grid', 'loop'],
                        help='插值模式: single(单张), grid(网格), loop(循环) (default: single)')
    parser.add_argument('--grid_size', type=int, default=4,
                        help='网格模式下的网格大小 (default: 4)')
    
    # 输出参数
    parser.add_argument('--output', type=str, default=None,
                        help='输出GIF路径')
    parser.add_argument('--output_dir', type=str, default='./outputs/interpolation',
                        help='输出目录 (default: ./outputs/interpolation)')
    parser.add_argument('--fps', type=int, default=30,
                        help='动画帧率 (default: 30)')
    
    # 随机种子
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子 (default: None)')
    
    # 设备
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备: cuda/cpu/auto (default: auto)')
    
    return parser.parse_args()


def get_device(device_arg):
    """获取计算设备"""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(device_arg)
    
    return device


def slerp(z1, z2, alpha):
    """
    球面线性插值 (Spherical Linear Interpolation)
    在潜在空间中进行更平滑的插值
    
    Args:
        z1: 起始向量
        z2: 结束向量
        alpha: 插值因子 [0, 1]
    
    Returns:
        插值后的向量
    """
    z1_norm = z1 / z1.norm(dim=-1, keepdim=True)
    z2_norm = z2 / z2.norm(dim=-1, keepdim=True)
    
    # 计算夹角
    omega = torch.acos(torch.clamp((z1_norm * z2_norm).sum(dim=-1, keepdim=True), -1, 1))
    sin_omega = torch.sin(omega)
    
    # 处理omega接近0的情况（线性插值）
    if sin_omega.abs().min() < 1e-6:
        return (1 - alpha) * z1 + alpha * z2
    
    # 球面插值
    return (torch.sin((1 - alpha) * omega) / sin_omega) * z1 + (torch.sin(alpha * omega) / sin_omega) * z2


def generate_single_interpolation(netG, nz, num_frames, device):
    """
    生成单张图像的插值动画
    
    Args:
        netG: 生成器模型
        nz: 潜在向量维度
        num_frames: 帧数
        device: 计算设备
    
    Returns:
        List[PIL.Image]: 动画帧列表
    """
    # 生成两个随机潜在向量
    z1 = torch.randn(1, nz, 1, 1, device=device)
    z2 = torch.randn(1, nz, 1, 1, device=device)
    
    frames = []
    
    with torch.no_grad():
        for i in range(num_frames):
            alpha = i / (num_frames - 1)
            
            # 使用球面插值
            z = slerp(z1.view(1, -1), z2.view(1, -1), alpha).view(1, nz, 1, 1)
            
            # 生成图像
            fake = netG(z)
            
            # 转换为PIL Image
            fake = denormalize(fake)
            fake = torch.clamp(fake, 0, 1)
            
            img_tensor = fake[0].cpu()
            ndarr = img_tensor.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
            frames.append(Image.fromarray(ndarr))
    
    return frames


def generate_loop_interpolation(netG, nz, num_frames, num_points, device):
    """
    生成循环插值动画（多个点之间依次插值并回到起点）
    
    Args:
        netG: 生成器模型
        nz: 潜在向量维度
        num_frames: 总帧数
        num_points: 插值点数量
        device: 计算设备
    
    Returns:
        List[PIL.Image]: 动画帧列表
    """
    # 生成多个随机潜在向量
    points = [torch.randn(1, nz, 1, 1, device=device) for _ in range(num_points)]
    points.append(points[0])  # 回到起点形成循环
    
    frames_per_segment = num_frames // num_points
    frames = []
    
    with torch.no_grad():
        for i in range(num_points):
            z1 = points[i]
            z2 = points[i + 1]
            
            for j in range(frames_per_segment):
                alpha = j / frames_per_segment
                
                # 使用球面插值
                z = slerp(z1.view(1, -1), z2.view(1, -1), alpha).view(1, nz, 1, 1)
                
                # 生成图像
                fake = netG(z)
                
                # 转换为PIL Image
                fake = denormalize(fake)
                fake = torch.clamp(fake, 0, 1)
                
                img_tensor = fake[0].cpu()
                ndarr = img_tensor.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
                frames.append(Image.fromarray(ndarr))
    
    return frames


def generate_grid_interpolation(netG, nz, num_frames, grid_size, device):
    """
    生成网格插值动画（多个图像同时进行插值）
    
    Args:
        netG: 生成器模型
        nz: 潜在向量维度
        num_frames: 帧数
        grid_size: 网格大小 (grid_size x grid_size)
        device: 计算设备
    
    Returns:
        List[PIL.Image]: 动画帧列表
    """
    num_images = grid_size * grid_size
    
    # 生成起始和结束的潜在向量
    z1 = torch.randn(num_images, nz, 1, 1, device=device)
    z2 = torch.randn(num_images, nz, 1, 1, device=device)
    
    frames = []
    
    with torch.no_grad():
        for i in range(num_frames):
            alpha = i / (num_frames - 1)
            
            # 使用球面插值
            z = slerp(z1.view(num_images, -1), z2.view(num_images, -1), alpha).view(num_images, nz, 1, 1)
            
            # 生成图像
            fake = netG(z)
            
            # 反归一化并裁剪
            fake = denormalize(fake)
            fake = torch.clamp(fake, 0, 1)
            
            # 创建网格图像
            from torchvision.utils import make_grid
            grid = make_grid(fake.cpu(), nrow=grid_size, padding=2, normalize=False)
            
            # 转换为PIL Image
            ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
            frames.append(Image.fromarray(ndarr))
    
    return frames


def main():
    """主函数"""
    args = parse_args()
    
    # 检查模型文件是否存在
    if not Path(args.model).exists():
        print(f"错误: 模型文件不存在: {args.model}")
        return
    
    # 设置随机种子
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        print(f"使用随机种子: {args.seed}")
    
    # 获取设备
    device = get_device(args.device)
    print(f"使用设备: {device}")
    
    # 加载模型
    print(f"加载模型: {args.model}")
    netG = Generator(nz=args.nz, ngf=args.ngf, nc=args.nc)
    state_dict = torch.load(args.model, map_location=device)
    netG.load_state_dict(state_dict)
    netG.to(device)
    netG.eval()
    print(f"模型加载成功")
    
    # 生成插值动画
    print(f"生成 {args.mode} 模式插值动画，共 {args.num_frames} 帧...")
    
    if args.mode == 'single':
        frames = generate_single_interpolation(netG, args.nz, args.num_frames, device)
    elif args.mode == 'loop':
        frames = generate_loop_interpolation(netG, args.nz, args.num_frames, args.num_points, device)
    elif args.mode == 'grid':
        frames = generate_grid_interpolation(netG, args.nz, args.num_frames, args.grid_size, device)
    else:
        print(f"未知模式: {args.mode}")
        return
    
    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = str(output_dir / f'interpolation_{args.mode}_{timestamp}.gif')
    
    # 计算帧持续时间（毫秒）
    duration = int(1000 / args.fps)
    
    # 保存GIF
    save_interpolation_gif(frames, output_path, duration=duration)
    print(f"插值动画已保存至: {output_path}")
    
    # 保存关键帧
    keyframes_dir = Path(args.output_dir) / 'keyframes'
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存首尾帧和中间帧
    keyframe_indices = [0, len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4, len(frames) - 1]
    for idx in keyframe_indices:
        frames[idx].save(keyframes_dir / f'keyframe_{idx:04d}.png')
    
    print(f"关键帧已保存至: {keyframes_dir}")


if __name__ == '__main__':
    main()

