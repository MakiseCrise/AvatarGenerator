"""
DCGAN 生成器网络 (NetG)
将100维随机噪声向量转换为64x64x3的动漫图像
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    DCGAN 生成器网络
    
    架构：
    - 输入: (batch_size, nz, 1, 1) 的噪声向量
    - 输出: (batch_size, nc, 64, 64) 的生成图像
    
    网络结构:
    - 5层转置卷积 (ConvTranspose2d)
    - 批量归一化 (BatchNorm2d)
    - ReLU激活函数 (中间层)
    - Tanh激活函数 (输出层，将值映射到[-1, 1])
    """
    
    def __init__(self, nz=100, ngf=64, nc=3):
        """
        Args:
            nz (int): 潜在向量维度 (latent vector size)
            ngf (int): 生成器特征图基数 (generator feature map size)
            nc (int): 输出图像通道数 (number of channels)
        """
        super(Generator, self).__init__()
        
        self.nz = nz
        self.ngf = ngf
        self.nc = nc
        
        # 主网络结构
        self.main = nn.Sequential(
            # 输入: (nz, 1, 1) -> 输出: (ngf*8, 4, 4)
            nn.ConvTranspose2d(nz, ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            # 输入: (ngf*8, 4, 4) -> 输出: (ngf*4, 8, 8)
            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # 输入: (ngf*4, 8, 8) -> 输出: (ngf*2, 16, 16)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # 输入: (ngf*2, 16, 16) -> 输出: (ngf, 32, 32)
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            # 输入: (ngf, 32, 32) -> 输出: (nc, 64, 64)
            nn.ConvTranspose2d(ngf, nc, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()  # 输出范围 [-1, 1]
        )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        """权重初始化"""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    def forward(self, z):
        """
        前向传播
        
        Args:
            z: 形状为 (batch_size, nz, 1, 1) 的噪声向量
               或 (batch_size, nz) 的向量（会自动调整形状）
        
        Returns:
            生成的图像，形状为 (batch_size, nc, 64, 64)
        """
        # 如果输入是 (batch_size, nz)，调整为 (batch_size, nz, 1, 1)
        if z.dim() == 2:
            z = z.view(z.size(0), z.size(1), 1, 1)
        
        return self.main(z)


def test_generator():
    """测试生成器网络"""
    nz = 100
    batch_size = 4
    
    # 创建生成器
    netG = Generator(nz=nz)
    
    # 创建随机噪声
    noise = torch.randn(batch_size, nz, 1, 1)
    
    # 生成图像
    fake_images = netG(noise)
    
    print(f"输入噪声形状: {noise.shape}")
    print(f"生成图像形状: {fake_images.shape}")
    print(f"生成器参数量: {sum(p.numel() for p in netG.parameters()):,}")
    
    return netG


if __name__ == "__main__":
    test_generator()

