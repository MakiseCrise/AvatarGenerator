"""
可视化工具模块
包含图像保存、损失曲线绘制等功能
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from PIL import Image


def denormalize(tensor, mean=0.5, std=0.5):
    """
    反归一化：将[-1, 1]范围的张量转换为[0, 1]
    
    Args:
        tensor: 归一化后的图像张量
        mean: 归一化使用的均值
        std: 归一化使用的标准差
    
    Returns:
        反归一化后的张量
    """
    return tensor * std + mean


def create_image_grid(images, nrow=8, padding=2, normalize=True):
    """
    创建图像网格
    
    Args:
        images: 形状为 (N, C, H, W) 的图像张量
        nrow: 每行显示的图像数量
        padding: 图像之间的填充
        normalize: 是否归一化到[0, 1]
    
    Returns:
        PIL.Image: 图像网格
    """
    # 确保在CPU上
    if images.is_cuda:
        images = images.cpu()
    
    # 反归一化
    if normalize:
        images = denormalize(images)
    
    # 裁剪到[0, 1]
    images = torch.clamp(images, 0, 1)
    
    # 创建网格
    grid = make_grid(images, nrow=nrow, padding=padding, normalize=False)
    
    # 转换为numpy数组
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    
    # 转换为PIL Image
    return Image.fromarray(ndarr)


def save_generated_images(
    images,
    save_path,
    nrow=8,
    padding=2,
    normalize=True
):
    """
    保存生成的图像网格
    
    Args:
        images: 形状为 (N, C, H, W) 的图像张量
        save_path: 保存路径
        nrow: 每行显示的图像数量
        padding: 图像之间的填充
        normalize: 是否反归一化
    """
    # 创建保存目录
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建并保存图像网格
    grid_image = create_image_grid(images, nrow=nrow, padding=padding, normalize=normalize)
    grid_image.save(save_path)
    
    return grid_image


def plot_loss_curves(
    g_losses: List[float],
    d_losses: List[float],
    save_path: str,
    title: str = "Training Loss",
    figsize: Tuple[int, int] = (12, 6)
):
    """
    绘制生成器和判别器的损失曲线
    
    Args:
        g_losses: 生成器损失列表
        d_losses: 判别器损失列表
        save_path: 保存路径
        title: 图表标题
        figsize: 图表大小
    """
    # 创建保存目录
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制损失曲线
    iterations = range(len(g_losses))
    ax.plot(iterations, g_losses, label='Generator Loss (Loss_G)', alpha=0.8, linewidth=1)
    ax.plot(iterations, d_losses, label='Discriminator Loss (Loss_D)', alpha=0.8, linewidth=1)
    
    # 设置标签
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 保存图表
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"损失曲线已保存至: {save_path}")


def plot_loss_curves_with_epochs(
    g_losses: List[float],
    d_losses: List[float],
    epoch_boundaries: List[int],
    save_path: str,
    title: str = "Training Loss",
    figsize: Tuple[int, int] = (14, 6)
):
    """
    绘制带有epoch标记的损失曲线
    
    Args:
        g_losses: 生成器损失列表
        d_losses: 判别器损失列表
        epoch_boundaries: 每个epoch结束时的迭代索引
        save_path: 保存路径
        title: 图表标题
        figsize: 图表大小
    """
    # 创建保存目录
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # 绘制完整的损失曲线
    iterations = range(len(g_losses))
    ax1.plot(iterations, g_losses, label='Loss_G', alpha=0.8, linewidth=0.5)
    ax1.plot(iterations, d_losses, label='Loss_D', alpha=0.8, linewidth=0.5)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{title} (per iteration)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 计算每个epoch的平均损失
    epoch_g_losses = []
    epoch_d_losses = []
    prev_idx = 0
    
    for idx in epoch_boundaries:
        if idx > prev_idx:
            epoch_g_losses.append(np.mean(g_losses[prev_idx:idx]))
            epoch_d_losses.append(np.mean(d_losses[prev_idx:idx]))
        prev_idx = idx
    
    # 绘制每个epoch的平均损失
    epochs = range(len(epoch_g_losses))
    ax2.plot(epochs, epoch_g_losses, 'o-', label='Loss_G', alpha=0.8, markersize=3)
    ax2.plot(epochs, epoch_d_losses, 'o-', label='Loss_D', alpha=0.8, markersize=3)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Average Loss')
    ax2.set_title(f'{title} (per epoch)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 保存图表
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"损失曲线已保存至: {save_path}")


def create_interpolation_frames(
    generator,
    z1: torch.Tensor,
    z2: torch.Tensor,
    num_frames: int = 60,
    device: str = 'cuda'
) -> List[Image.Image]:
    """
    在两个潜在向量之间进行插值，生成动画帧
    
    Args:
        generator: 生成器模型
        z1: 起始潜在向量
        z2: 结束潜在向量
        num_frames: 帧数
        device: 计算设备
    
    Returns:
        List[PIL.Image]: 插值帧列表
    """
    generator.eval()
    frames = []
    
    with torch.no_grad():
        for i in range(num_frames):
            # 线性插值
            alpha = i / (num_frames - 1)
            z = (1 - alpha) * z1 + alpha * z2
            
            # 生成图像
            fake = generator(z.to(device))
            
            # 转换为PIL Image
            fake = denormalize(fake)
            fake = torch.clamp(fake, 0, 1)
            
            # 转换单张图像
            img_tensor = fake[0].cpu()
            ndarr = img_tensor.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
            frames.append(Image.fromarray(ndarr))
    
    return frames


def save_interpolation_gif(
    frames: List[Image.Image],
    save_path: str,
    duration: int = 100,
    loop: int = 0
):
    """
    保存插值动画为GIF
    
    Args:
        frames: 帧列表
        save_path: 保存路径
        duration: 每帧持续时间（毫秒）
        loop: 循环次数（0表示无限循环）
    """
    # 创建保存目录
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存GIF
    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=loop
    )
    
    print(f"插值动画已保存至: {save_path}")


def display_sample_images(dataloader, num_images=64, save_path=None):
    """
    显示数据集中的样本图像
    
    Args:
        dataloader: 数据加载器
        num_images: 显示的图像数量
        save_path: 可选的保存路径
    """
    # 获取一批图像
    images, _ = next(iter(dataloader))
    images = images[:num_images]
    
    # 创建图像网格
    grid_image = create_image_grid(images, nrow=8)
    
    if save_path:
        grid_image.save(save_path)
        print(f"样本图像已保存至: {save_path}")
    
    return grid_image


if __name__ == "__main__":
    # 测试可视化功能
    print("测试可视化模块...")
    
    # 创建假的损失数据
    g_losses = [2.0 - i * 0.01 + np.random.randn() * 0.1 for i in range(1000)]
    d_losses = [0.5 + np.random.randn() * 0.1 for i in range(1000)]
    
    # 测试绘制损失曲线
    plot_loss_curves(
        g_losses, 
        d_losses, 
        "./outputs/plots/test_loss.png",
        title="Test Loss Curve"
    )
    
    print("可视化模块测试完成")

