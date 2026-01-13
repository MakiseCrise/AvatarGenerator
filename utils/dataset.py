"""
数据集下载、加载和预处理模块
支持自动从Kaggle下载anime-face数据集
"""

import os
import zipfile
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def download_dataset(data_dir="./data", dataset_name="splcher/animefacedataset"):
    """
    从Kaggle下载动漫头像数据集
    
    Args:
        data_dir (str): 数据保存目录
        dataset_name (str): Kaggle数据集名称
    
    Returns:
        str: 图像文件夹路径
    """
    data_path = Path(data_dir)
    images_path = data_path / "images"
    
    # 如果图像目录已存在且包含文件，跳过下载
    if images_path.exists() and any(images_path.iterdir()):
        print(f"数据集已存在于 {images_path}")
        return str(images_path)
    
    print("正在下载动漫头像数据集...")
    
    try:
        import kagglehub
        
        # 下载数据集
        dataset_path = kagglehub.dataset_download(dataset_name)
        print(f"数据集下载至: {dataset_path}")
        
        # 创建目标目录
        data_path.mkdir(parents=True, exist_ok=True)
        images_path.mkdir(parents=True, exist_ok=True)
        
        # 查找并复制图像文件
        source_path = Path(dataset_path)
        
        # 查找所有图像文件
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(source_path.rglob(f"*{ext}"))
            image_files.extend(source_path.rglob(f"*{ext.upper()}"))
        
        print(f"找到 {len(image_files)} 张图像")
        
        # 复制图像到目标目录
        for i, img_path in enumerate(image_files):
            dst_path = images_path / f"{i:06d}{img_path.suffix}"
            shutil.copy2(img_path, dst_path)
            
            if (i + 1) % 10000 == 0:
                print(f"已复制 {i + 1} 张图像...")
        
        print(f"数据集准备完成，共 {len(image_files)} 张图像")
        return str(images_path)
        
    except ImportError:
        print("请安装 kagglehub: pip install kagglehub")
        print("并配置Kaggle API密钥")
        raise
    except Exception as e:
        print(f"下载失败: {e}")
        print("\n请手动下载数据集:")
        print("1. 访问 https://www.kaggle.com/datasets/splcher/animefacedataset")
        print("2. 下载并解压到 ./data/images/ 目录")
        raise


def get_transforms(image_size=64):
    """
    获取数据预处理变换
    
    Args:
        image_size (int): 目标图像尺寸
    
    Returns:
        torchvision.transforms.Compose: 数据变换组合
    """
    return transforms.Compose([
        transforms.Resize(image_size),           # 缩放图像
        transforms.CenterCrop(image_size),       # 中心裁剪
        transforms.ToTensor(),                    # 转换为张量 [0, 1]
        transforms.Normalize(                     # 归一化到 [-1, 1]
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])


def get_dataloader(
    data_dir="./data/images",
    image_size=64,
    batch_size=128,
    num_workers=4,
    shuffle=True,
    auto_download=True
):
    """
    创建数据加载器
    
    Args:
        data_dir (str): 图像目录路径
        image_size (int): 图像尺寸
        batch_size (int): 批次大小
        num_workers (int): 数据加载线程数
        shuffle (bool): 是否打乱数据
        auto_download (bool): 如果数据不存在是否自动下载
    
    Returns:
        torch.utils.data.DataLoader: 数据加载器
    """
    data_path = Path(data_dir)
    
    # 检查数据是否存在
    if not data_path.exists() or not any(data_path.iterdir()):
        if auto_download:
            # 自动下载数据集
            parent_dir = data_path.parent
            data_dir = download_dataset(str(parent_dir))
        else:
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    
    # 创建数据集
    # 使用ImageFolder，需要将图像放在子目录中
    # 我们创建一个临时的目录结构
    
    # 检查是否需要创建子目录结构
    parent_path = data_path.parent
    folder_path = parent_path / "dataset" / "anime"
    
    if not folder_path.exists():
        print("正在创建数据集目录结构...")
        folder_path.mkdir(parents=True, exist_ok=True)
        
        # 创建符号链接或复制文件
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
        for img_path in data_path.iterdir():
            if img_path.suffix.lower() in image_extensions:
                dst_path = folder_path / img_path.name
                if not dst_path.exists():
                    # 使用符号链接节省空间
                    try:
                        os.symlink(img_path.absolute(), dst_path)
                    except OSError:
                        # Windows可能不支持符号链接，使用复制
                        shutil.copy2(img_path, dst_path)
        
        print(f"数据集目录结构创建完成")
    
    # 使用ImageFolder加载数据
    dataset = datasets.ImageFolder(
        root=str(parent_path / "dataset"),
        transform=get_transforms(image_size)
    )
    
    print(f"加载了 {len(dataset)} 张图像")
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # 丢弃不完整的最后一个批次
    )
    
    return dataloader


def test_dataloader():
    """测试数据加载器"""
    print("测试数据加载器...")
    
    try:
        dataloader = get_dataloader(
            data_dir="./data/images",
            batch_size=4,
            num_workers=0,
            auto_download=True
        )
        
        # 获取一个批次
        images, labels = next(iter(dataloader))
        
        print(f"批次图像形状: {images.shape}")
        print(f"图像值范围: [{images.min():.2f}, {images.max():.2f}]")
        print(f"数据加载器批次数: {len(dataloader)}")
        
        return dataloader
        
    except Exception as e:
        print(f"测试失败: {e}")
        return None


if __name__ == "__main__":
    test_dataloader()

