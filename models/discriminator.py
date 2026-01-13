"""
DCGAN 判别器网络 (NetD)
判断输入的64x64x3图像是真实图像还是生成图像
"""

import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """
    DCGAN 判别器网络
    
    架构：
    - 输入: (batch_size, nc, 64, 64) 的图像
    - 输出: (batch_size, 1, 1, 1) 的logits值（未经sigmoid）
    
    网络结构:
    - 5层卷积 (Conv2d)
    - 批量归一化 (BatchNorm2d，第一层除外)
    - LeakyReLU激活函数 (斜率0.2)
    - 最后输出logits，配合BCEWithLogitsLoss使用
    """
    
    def __init__(self, nc=3, ndf=64):
        """
        Args:
            nc (int): 输入图像通道数 (number of channels)
            ndf (int): 判别器特征图基数 (discriminator feature map size)
        """
        super(Discriminator, self).__init__()
        
        self.nc = nc
        self.ndf = ndf
        
        # 主网络结构
        self.main = nn.Sequential(
            # 输入: (nc, 64, 64) -> 输出: (ndf, 32, 32)
            # 第一层不使用BatchNorm
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 输入: (ndf, 32, 32) -> 输出: (ndf*2, 16, 16)
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 输入: (ndf*2, 16, 16) -> 输出: (ndf*4, 8, 8)
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 输入: (ndf*4, 8, 8) -> 输出: (ndf*8, 4, 4)
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 输入: (ndf*8, 4, 4) -> 输出: (1, 1, 1)
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0, bias=False)
            # 不使用Sigmoid，因为我们使用BCEWithLogitsLoss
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
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 形状为 (batch_size, nc, 64, 64) 的图像
        
        Returns:
            logits值，形状为 (batch_size, 1, 1, 1)
            使用 .view(-1) 可以展平为 (batch_size,)
        """
        return self.main(x)


def test_discriminator():
    """测试判别器网络"""
    nc = 3
    batch_size = 4
    image_size = 64
    
    # 创建判别器
    netD = Discriminator(nc=nc)
    
    # 创建随机图像
    fake_images = torch.randn(batch_size, nc, image_size, image_size)
    
    # 判别图像
    output = netD(fake_images)
    
    print(f"输入图像形状: {fake_images.shape}")
    print(f"输出logits形状: {output.shape}")
    print(f"展平后形状: {output.view(-1).shape}")
    print(f"判别器参数量: {sum(p.numel() for p in netD.parameters()):,}")
    
    return netD


if __name__ == "__main__":
    test_discriminator()

