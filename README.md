# DCGAN 动漫人物头像生成系统

基于深度卷积生成对抗网络（DCGAN）的动漫人物头像自动生成系统。

## 项目简介

本项目实现了一个完整的DCGAN模型，用于生成高质量的动漫人物头像。通过对抗性训练机制，生成器学习从随机噪声生成逼真的动漫图像，而判别器则不断提升区分真假图像的能力。

### 主要功能

- 🎨 **自动生成动漫头像**：从100维随机噪声生成64×64像素的动漫人物头像
- 📊 **训练过程可视化**：实时保存生成样本，绘制损失曲线
- 🔄 **潜在空间插值**：生成平滑的图像变换动画（GIF）
- 💾 **检查点保存**：支持从任意检查点恢复训练
- 📥 **自动数据下载**：自动从Kaggle下载动漫头像数据集

## 项目结构

```
animatorDefender/
├── data/                      # 数据集目录（自动下载）
├── outputs/
│   ├── images/                # 生成的图像样本
│   ├── checkpoints/           # 模型检查点
│   └── plots/                 # 损失曲线图
├── models/
│   ├── __init__.py
│   ├── generator.py           # 生成器网络 (NetG)
│   └── discriminator.py       # 判别器网络 (NetD)
├── utils/
│   ├── __init__.py
│   ├── dataset.py             # 数据集下载与加载
│   └── visualization.py       # 可视化工具
├── train.py                   # 主训练脚本
├── generate.py                # 图像生成脚本
├── interpolate.py             # 潜在空间插值动画
├── requirements.txt           # 项目依赖
└── README.md                  # 项目说明
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA（推荐，用于GPU加速）

## 安装

1. 克隆项目或进入项目目录：

```bash
cd animatorDefender
```

2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 配置Kaggle API（用于自动下载数据集）：

```bash
# 从 https://www.kaggle.com/settings 下载 kaggle.json
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## 使用方法

### 1. 训练模型

使用默认参数训练：

```bash
python train.py
```

自定义训练参数：

```bash
python train.py --epochs 50 --batch_size 64 --lr 0.0002
```

从检查点恢复训练：

```bash
python train.py --resume outputs/checkpoints/checkpoint_epoch_49.pth
```

#### 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 100 | 训练轮数 |
| `--batch_size` | 128 | 批次大小 |
| `--lr` | 0.0002 | 学习率 |
| `--nz` | 100 | 潜在向量维度 |
| `--ngf` | 64 | 生成器特征图基数 |
| `--ndf` | 64 | 判别器特征图基数 |
| `--save_interval` | 5 | 模型保存间隔（epoch） |
| `--sample_interval` | 100 | 图像采样间隔（iteration） |

### 2. 生成图像

使用训练好的模型生成图像：

```bash
python generate.py --model outputs/checkpoints/generator_final.pth
```

生成更多图像：

```bash
python generate.py --model outputs/checkpoints/generator_final.pth --num_images 100
```

使用固定随机种子：

```bash
python generate.py --model outputs/checkpoints/generator_final.pth --seed 42
```

### 3. 潜在空间插值

生成单张图像的变换动画：

```bash
python interpolate.py --model outputs/checkpoints/generator_final.pth
```

生成网格动画：

```bash
python interpolate.py --model outputs/checkpoints/generator_final.pth --mode grid --grid_size 4
```

生成循环动画：

```bash
python interpolate.py --model outputs/checkpoints/generator_final.pth --mode loop --num_points 6
```

## 模型架构

### 生成器 (NetG)

将100维随机噪声向量转换为64×64×3的RGB图像。

```
输入: (batch_size, 100, 1, 1)
     ↓ ConvTranspose2d(100, 512, 4, 1, 0) + BN + ReLU
     ↓ ConvTranspose2d(512, 256, 4, 2, 1) + BN + ReLU  
     ↓ ConvTranspose2d(256, 128, 4, 2, 1) + BN + ReLU
     ↓ ConvTranspose2d(128, 64, 4, 2, 1) + BN + ReLU
     ↓ ConvTranspose2d(64, 3, 4, 2, 1) + Tanh
输出: (batch_size, 3, 64, 64)
```

### 判别器 (NetD)

判断输入图像是真实图像还是生成图像。

```
输入: (batch_size, 3, 64, 64)
     ↓ Conv2d(3, 64, 4, 2, 1) + LeakyReLU(0.2)
     ↓ Conv2d(64, 128, 4, 2, 1) + BN + LeakyReLU(0.2)
     ↓ Conv2d(128, 256, 4, 2, 1) + BN + LeakyReLU(0.2)
     ↓ Conv2d(256, 512, 4, 2, 1) + BN + LeakyReLU(0.2)
     ↓ Conv2d(512, 1, 4, 1, 0)
输出: (batch_size, 1, 1, 1) → logits
```

## 训练过程

训练过程中会自动：

1. **保存图像样本**：每100个iteration保存一次生成图像（`outputs/images/epoch_X_step_Y.png`）
2. **保存模型检查点**：每5个epoch保存一次完整检查点（`outputs/checkpoints/checkpoint_epoch_X.pth`）
3. **保存生成器权重**：每5个epoch保存生成器权重（`outputs/checkpoints/generator_epoch_X.pth`）
4. **绘制损失曲线**：训练结束后保存损失曲线图（`outputs/plots/training_loss.png`）

## 数据集

默认使用 [Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset)，包含约63,000张动漫人物头像。

数据集会在首次运行时自动下载。如果自动下载失败，可以手动下载：

1. 访问 https://www.kaggle.com/datasets/splcher/animefacedataset
2. 下载并解压到 `data/images/` 目录

## 实验结果

### 训练过程对比

下图展示了模型从随机噪声逐步学习生成动漫头像的过程：

#### 初始阶段（Epoch 0）- 随机噪声

训练开始时，生成器输出完全是随机噪声，没有任何有意义的结构：

![初始阶段](outputs/images/epoch_0_step_0.png)

#### 训练中期（Epoch 2-3）- 特征涌现

经过几个epoch的训练，模型开始学习到基本的面部结构，出现眼睛、头发等特征：

![训练中期](outputs/images/epoch_3_step_400.png)

#### 最终生成效果

训练完成后，模型能够生成具有明显动漫风格的人物头像，包括多样化的发色、眼睛和面部轮廓：

![最终效果](outputs/images/final_generated.png)

### 损失曲线

下图展示了训练过程中生成器（Loss_G）和判别器（Loss_D）的损失变化：

![训练损失曲线](outputs/plots/training_loss.png)

**曲线分析**：
- **蓝色曲线（Loss_G）**：生成器损失，初期较高后逐渐趋于稳定
- **橙色曲线（Loss_D）**：判别器损失，保持相对稳定
- 两者达到动态平衡，表明生成器和判别器在对抗训练中共同进步

### 潜在空间插值

通过在潜在空间中进行插值，可以生成两个动漫头像之间的平滑过渡动画，证明模型学习到了连续的图像表示：

![潜在空间插值](outputs/interpolation/interpolation_single_20260113_125619.gif)

### 生成图像展示

使用训练好的模型随机生成的动漫头像样本：

![生成的动漫头像](outputs/generated/generated_20260113_125544.png)

## 常见问题

### 1. CUDA内存不足

减小批次大小：

```bash
python train.py --batch_size 32
```

### 2. 数据集下载失败

手动下载数据集并放置到 `data/images/` 目录。

### 3. 训练不稳定

- 尝试减小学习率：`--lr 0.0001`
- 增加训练轮数：`--epochs 200`

## 参考文献

1. Goodfellow, I., et al. "Generative Adversarial Nets." NIPS 2014.
2. Radford, A., et al. "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks." ICLR 2016.

## 许可证

本项目仅供学习和研究使用。

