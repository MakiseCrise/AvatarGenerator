"""
DCGAN 动漫人物头像生成 - 主训练脚本

使用方法:
    python train.py                          # 使用默认参数训练
    python train.py --epochs 50              # 训练50个epoch
    python train.py --resume checkpoint.pth  # 从检查点恢复训练
"""

import os
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models import Generator, Discriminator
from utils import get_dataloader, save_generated_images, plot_loss_curves


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='DCGAN 动漫人物头像生成训练')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='./data/images',
                        help='图像数据目录 (default: ./data/images)')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='输出目录 (default: ./outputs)')
    
    # 模型参数
    parser.add_argument('--image_size', type=int, default=64,
                        help='图像尺寸 (default: 64)')
    parser.add_argument('--nz', type=int, default=100,
                        help='潜在向量维度 (default: 100)')
    parser.add_argument('--ngf', type=int, default=64,
                        help='生成器特征图基数 (default: 64)')
    parser.add_argument('--ndf', type=int, default=64,
                        help='判别器特征图基数 (default: 64)')
    parser.add_argument('--nc', type=int, default=3,
                        help='图像通道数 (default: 3)')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数 (default: 100)')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='批次大小 (default: 128)')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='学习率 (default: 0.0002)')
    parser.add_argument('--beta1', type=float, default=0.5,
                        help='Adam优化器beta1 (default: 0.5)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数 (default: 4)')
    
    # 保存参数
    parser.add_argument('--save_interval', type=int, default=5,
                        help='模型保存间隔（epoch）(default: 5)')
    parser.add_argument('--sample_interval', type=int, default=100,
                        help='图像采样间隔（iteration）(default: 100)')
    parser.add_argument('--num_samples', type=int, default=64,
                        help='采样图像数量 (default: 64)')
    
    # 恢复训练
    parser.add_argument('--resume', type=str, default=None,
                        help='从检查点恢复训练的路径')
    
    # 设备
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备: cuda/cpu/auto (default: auto)')
    
    return parser.parse_args()


def setup_directories(output_dir):
    """创建输出目录结构"""
    dirs = {
        'images': Path(output_dir) / 'images',
        'checkpoints': Path(output_dir) / 'checkpoints',
        'plots': Path(output_dir) / 'plots'
    }
    
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    
    return dirs


def get_device(device_arg):
    """获取计算设备"""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"使用GPU: {torch.cuda.get_device_name(0)}")
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
            print("使用Apple MPS")
        else:
            device = torch.device('cpu')
            print("使用CPU")
    else:
        device = torch.device(device_arg)
        print(f"使用设备: {device}")
    
    return device


def train_one_epoch(
    epoch,
    dataloader,
    netG,
    netD,
    optimizerG,
    optimizerD,
    criterion,
    device,
    nz,
    fixed_noise,
    dirs,
    sample_interval,
    g_losses,
    d_losses
):
    """训练一个epoch"""
    
    netG.train()
    netD.train()
    
    # 用于计算epoch平均损失
    epoch_g_loss = 0.0
    epoch_d_loss = 0.0
    
    # 创建进度条
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), 
                desc=f'Epoch {epoch}', ncols=100)
    
    for i, (real_images, _) in pbar:
        batch_size = real_images.size(0)
        
        # 将真实图像移到设备
        real_images = real_images.to(device)
        
        # 创建标签
        real_label = torch.ones(batch_size, device=device)
        fake_label = torch.zeros(batch_size, device=device)
        
        # ========================================
        # (1) 更新判别器: 最大化 log(D(x)) + log(1 - D(G(z)))
        # ========================================
        netD.zero_grad()
        
        # 使用真实图像训练
        output_real = netD(real_images).view(-1)
        loss_d_real = criterion(output_real, real_label)
        loss_d_real.backward()
        D_x = torch.sigmoid(output_real).mean().item()
        
        # 使用生成图像训练
        noise = torch.randn(batch_size, nz, 1, 1, device=device)
        fake_images = netG(noise)
        output_fake = netD(fake_images.detach()).view(-1)
        loss_d_fake = criterion(output_fake, fake_label)
        loss_d_fake.backward()
        D_G_z1 = torch.sigmoid(output_fake).mean().item()
        
        # 计算判别器总损失
        loss_d = loss_d_real + loss_d_fake
        optimizerD.step()
        
        # ========================================
        # (2) 更新生成器: 最大化 log(D(G(z)))
        # ========================================
        netG.zero_grad()
        
        # 生成器希望判别器认为生成的图像是真实的
        output = netD(fake_images).view(-1)
        loss_g = criterion(output, real_label)
        loss_g.backward()
        D_G_z2 = torch.sigmoid(output).mean().item()
        
        optimizerG.step()
        
        # 记录损失
        g_losses.append(loss_g.item())
        d_losses.append(loss_d.item())
        epoch_g_loss += loss_g.item()
        epoch_d_loss += loss_d.item()
        
        # 更新进度条
        pbar.set_postfix({
            'Loss_D': f'{loss_d.item():.4f}',
            'Loss_G': f'{loss_g.item():.4f}',
            'D(x)': f'{D_x:.4f}',
            'D(G(z))': f'{D_G_z1:.4f}/{D_G_z2:.4f}'
        })
        
        # 定期保存生成的图像
        if i % sample_interval == 0:
            with torch.no_grad():
                fake_samples = netG(fixed_noise).detach().cpu()
            
            save_path = dirs['images'] / f'epoch_{epoch}_step_{i}.png'
            save_generated_images(fake_samples, str(save_path))
    
    # 返回epoch平均损失
    num_batches = len(dataloader)
    return epoch_g_loss / num_batches, epoch_d_loss / num_batches


def train(args):
    """主训练函数"""
    
    print("=" * 60)
    print("DCGAN 动漫人物头像生成 - 训练开始")
    print("=" * 60)
    
    # 设置随机种子（可选，确保可复现性）
    torch.manual_seed(42)
    
    # 获取设备
    device = get_device(args.device)
    
    # 创建输出目录
    dirs = setup_directories(args.output_dir)
    print(f"输出目录: {args.output_dir}")
    
    # 加载数据
    print("\n加载数据集...")
    dataloader = get_dataloader(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        auto_download=True
    )
    print(f"数据加载完成，共 {len(dataloader)} 个批次")
    
    # 创建模型
    print("\n创建模型...")
    netG = Generator(nz=args.nz, ngf=args.ngf, nc=args.nc).to(device)
    netD = Discriminator(nc=args.nc, ndf=args.ndf).to(device)
    
    print(f"生成器参数量: {sum(p.numel() for p in netG.parameters()):,}")
    print(f"判别器参数量: {sum(p.numel() for p in netD.parameters()):,}")
    
    # 损失函数和优化器
    criterion = nn.BCEWithLogitsLoss()
    optimizerG = optim.Adam(netG.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    
    # 起始epoch
    start_epoch = 0
    
    # 从检查点恢复
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"\n从检查点恢复: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            
            netG.load_state_dict(checkpoint['netG_state_dict'])
            netD.load_state_dict(checkpoint['netD_state_dict'])
            optimizerG.load_state_dict(checkpoint['optimizerG_state_dict'])
            optimizerD.load_state_dict(checkpoint['optimizerD_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            
            print(f"从 epoch {start_epoch} 恢复训练")
        else:
            print(f"检查点文件不存在: {args.resume}")
    
    # 创建固定的噪声向量用于可视化
    fixed_noise = torch.randn(args.num_samples, args.nz, 1, 1, device=device)
    
    # 记录损失
    g_losses = []
    d_losses = []
    epoch_g_losses = []
    epoch_d_losses = []
    
    # 开始训练
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)
    
    start_time = datetime.now()
    
    for epoch in range(start_epoch, args.epochs):
        # 训练一个epoch
        avg_g_loss, avg_d_loss = train_one_epoch(
            epoch=epoch,
            dataloader=dataloader,
            netG=netG,
            netD=netD,
            optimizerG=optimizerG,
            optimizerD=optimizerD,
            criterion=criterion,
            device=device,
            nz=args.nz,
            fixed_noise=fixed_noise,
            dirs=dirs,
            sample_interval=args.sample_interval,
            g_losses=g_losses,
            d_losses=d_losses
        )
        
        epoch_g_losses.append(avg_g_loss)
        epoch_d_losses.append(avg_d_loss)
        
        print(f"Epoch [{epoch}/{args.epochs}] 平均损失 - Loss_G: {avg_g_loss:.4f}, Loss_D: {avg_d_loss:.4f}")
        
        # 定期保存模型
        if (epoch + 1) % args.save_interval == 0 or epoch == args.epochs - 1:
            checkpoint_path = dirs['checkpoints'] / f'checkpoint_epoch_{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'netG_state_dict': netG.state_dict(),
                'netD_state_dict': netD.state_dict(),
                'optimizerG_state_dict': optimizerG.state_dict(),
                'optimizerD_state_dict': optimizerD.state_dict(),
                'g_losses': g_losses,
                'd_losses': d_losses,
            }, str(checkpoint_path))
            print(f"模型已保存至: {checkpoint_path}")
            
            # 同时保存生成器权重（方便推理使用）
            generator_path = dirs['checkpoints'] / f'generator_epoch_{epoch}.pth'
            torch.save(netG.state_dict(), str(generator_path))
    
    # 训练完成
    end_time = datetime.now()
    training_time = end_time - start_time
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"总训练时间: {training_time}")
    print("=" * 60)
    
    # 绘制损失曲线
    print("\n绘制损失曲线...")
    plot_loss_curves(
        g_losses=g_losses,
        d_losses=d_losses,
        save_path=str(dirs['plots'] / 'training_loss.png'),
        title='DCGAN Training Loss'
    )
    
    # 保存最终生成的图像
    print("\n生成最终图像...")
    with torch.no_grad():
        final_images = netG(fixed_noise).detach().cpu()
    
    save_generated_images(
        final_images,
        str(dirs['images'] / 'final_generated.png'),
        nrow=8
    )
    print(f"最终生成图像已保存至: {dirs['images'] / 'final_generated.png'}")
    
    # 保存最终模型
    final_model_path = dirs['checkpoints'] / 'generator_final.pth'
    torch.save(netG.state_dict(), str(final_model_path))
    print(f"最终模型已保存至: {final_model_path}")
    
    return netG, netD


def main():
    """主函数"""
    args = parse_args()
    
    # 打印参数
    print("\n训练参数:")
    print("-" * 40)
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("-" * 40)
    
    # 开始训练
    train(args)


if __name__ == '__main__':
    main()

