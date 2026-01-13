"""
DCGAN 动漫人物头像生成 - 图像生成脚本

使用训练好的生成器模型生成动漫头像图像

使用方法:
    python generate.py --model outputs/checkpoints/generator_final.pth
    python generate.py --model outputs/checkpoints/generator_final.pth --num_images 16
    python generate.py --model outputs/checkpoints/generator_final.pth --seed 42
"""

import argparse
from pathlib import Path
from datetime import datetime

import torch

from models import Generator
from utils import save_generated_images, create_image_grid


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='DCGAN 动漫头像生成')
    
    # 模型参数
    parser.add_argument('--model', type=str, required=True,
                        help='生成器模型路径 (.pth文件)')
    parser.add_argument('--nz', type=int, default=100,
                        help='潜在向量维度 (default: 100)')
    parser.add_argument('--ngf', type=int, default=64,
                        help='生成器特征图基数 (default: 64)')
    parser.add_argument('--nc', type=int, default=3,
                        help='图像通道数 (default: 3)')
    
    # 生成参数
    parser.add_argument('--num_images', type=int, default=64,
                        help='生成图像数量 (default: 64)')
    parser.add_argument('--nrow', type=int, default=8,
                        help='图像网格每行图像数 (default: 8)')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子 (default: None)')
    
    # 输出参数
    parser.add_argument('--output', type=str, default=None,
                        help='输出图像路径 (default: outputs/generated/generated_TIMESTAMP.png)')
    parser.add_argument('--output_dir', type=str, default='./outputs/generated',
                        help='输出目录 (default: ./outputs/generated)')
    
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


def generate_images(
    model_path,
    num_images=64,
    nz=100,
    ngf=64,
    nc=3,
    device='cuda',
    seed=None
):
    """
    使用训练好的生成器生成图像
    
    Args:
        model_path: 生成器模型路径
        num_images: 生成图像数量
        nz: 潜在向量维度
        ngf: 生成器特征图基数
        nc: 图像通道数
        device: 计算设备
        seed: 随机种子
    
    Returns:
        torch.Tensor: 生成的图像张量
    """
    # 设置随机种子
    if seed is not None:
        torch.manual_seed(seed)
        print(f"使用随机种子: {seed}")
    
    # 加载模型
    print(f"加载模型: {model_path}")
    netG = Generator(nz=nz, ngf=ngf, nc=nc)
    
    # 加载权重
    state_dict = torch.load(model_path, map_location=device)
    netG.load_state_dict(state_dict)
    netG.to(device)
    netG.eval()
    
    print(f"模型加载成功，参数量: {sum(p.numel() for p in netG.parameters()):,}")
    
    # 生成随机噪声
    noise = torch.randn(num_images, nz, 1, 1, device=device)
    
    # 生成图像
    print(f"生成 {num_images} 张图像...")
    with torch.no_grad():
        generated_images = netG(noise).cpu()
    
    return generated_images


def main():
    """主函数"""
    args = parse_args()
    
    # 检查模型文件是否存在
    if not Path(args.model).exists():
        print(f"错误: 模型文件不存在: {args.model}")
        return
    
    # 获取设备
    device = get_device(args.device)
    print(f"使用设备: {device}")
    
    # 生成图像
    images = generate_images(
        model_path=args.model,
        num_images=args.num_images,
        nz=args.nz,
        ngf=args.ngf,
        nc=args.nc,
        device=device,
        seed=args.seed
    )
    
    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = str(output_dir / f'generated_{timestamp}.png')
    
    # 保存图像
    save_generated_images(images, output_path, nrow=args.nrow)
    print(f"生成图像已保存至: {output_path}")
    
    # 额外保存单独的图像（可选）
    if args.num_images <= 16:
        single_dir = Path(args.output_dir) / 'singles'
        single_dir.mkdir(parents=True, exist_ok=True)
        
        from utils.visualization import denormalize
        from PIL import Image
        
        for i, img_tensor in enumerate(images):
            img_tensor = denormalize(img_tensor)
            img_tensor = torch.clamp(img_tensor, 0, 1)
            ndarr = img_tensor.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
            img = Image.fromarray(ndarr)
            img.save(single_dir / f'image_{i:03d}.png')
        
        print(f"单独图像已保存至: {single_dir}")


if __name__ == '__main__':
    main()

