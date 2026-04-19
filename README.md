# 🐱 Cat vs Dog Classification with ResNet18

https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white
https://img.shields.io/badge/Python-3.8+-3776ab?logo=python&logoColor=white
https://img.shields.io/badge/License-MIT-green.svg
[https://img.shields.io/badge/code%2520style-black-000000.svg](https://img.shields.io/badge/code%20style-black-000000.svg)

一个结构清晰、工程规范的猫狗图像分类项目，基于 PyTorch 和预训练 ResNet18。本项目不仅是分类任务的快速实践，更展示了**工业级炼丹脚本**的标准写法：从配置管理、随机种子固定，到混合精度训练、最佳模型保存，一应俱全。

## ✨ 亮点速览

- **📦 集中式配置管理**：所有超参数统一收口到 `Config` 类，告别散落各处的魔数。
- **🎲 严格可复现性**：`seed_everything()` 锁定 Python、NumPy、PyTorch、cuDNN 所有随机源。
- **🖼️ 灵活的数据增强分离**：通过 `MapDataset` 包装器，优雅地为训练集和验证集分配不同的数据增强策略。
- **⚡ AMP 混合精度训练**：利用 `torch.cuda.amp` 显著降低显存占用并提升训练速度。
- **🏆 最佳模型自动保存**：仅当验证准确率刷新历史最高时，才覆盖保存模型权重。
- **📊 实时进度可视化**：集成 `tqdm`，训练进度与当前 loss 一目了然。

## 📁 项目结构

text

```
CatVsDog/
├── CatVsDog.py                # 核心训练脚本
├── README.md                  # 项目说明文档
├── requirements.txt           # 环境依赖列表
├── best_catdog_resnet18.pth   # (训练后生成) 最佳模型权重
├── .gitignore
└── PetImages/                 # 数据集目录 (需自行下载)
    ├── Cat/
    └── Dog/
```



## 🚀 快速开始

### 1. 环境准备

建议使用 conda 创建独立虚拟环境：

bash

```
conda create -n catdog python=3.9
conda activate catdog
```



安装所需依赖：

bash

```
pip install -r requirements.txt
```



### 2. 准备数据集

本项目使用 Kaggle 经典的 [Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats) 数据集。请按以下结构放置：

text

```
PetImages/
├── Cat/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
└── Dog/
    ├── 0.jpg
    ├── 1.jpg
    └── ...
```



> ⚠️ **注意**：原始数据集中存在少量损坏图片，脚本已通过 `ImageFile.LOAD_TRUNCATED_IMAGES = True` 进行了兼容处理，但仍建议提前清洗以获得最佳效果。

### 3. 修改配置

打开 `CatVsDog.py`，在 `Config` 类中将 `DATA_PATH` 改为你的数据集实际路径：

python

```
class Config:
    DATA_PATH = r'/path/to/your/PetImages'
    # ... 其他配置可按需调整
```



### 4. 启动训练

bash

```
python CatVsDog.py
```



训练过程中，终端会实时显示类似以下信息：

text

```
🔥 炼丹炉点火完毕！当前使用引擎: CUDA
📂 正在加载与切分数据集...
🧠 正在构建模型架构...

⚔️ 开始工业级炼丹流程...
Epoch [1/10] | 耗时: 84s | Train Loss: 0.3124 | Val Acc: 97.85%
   🌟 发现新最高分！模型已成功保存至 best_catdog_resnet18.pth
...
🎉 炼丹全部结束！历史最高准确率为: 98.52%
```



## 📊 预期结果

在默认配置（冻结 ResNet18 骨干，仅训练分类头，10 个 epoch）下，验证集准确率可稳定达到 **97.5% ~ 98.5%**。

| 指标                     | 数值      |
| :----------------------- | :-------- |
| 训练集 Loss              | ~0.30     |
| 验证集 Accuracy          | **98.2%** |
| 单 Epoch 时间 (RTX 4090) | ~80 秒    |

## 🔧 核心代码解析

### 1. 集中式配置 (`Config`)

将所有可调参数内聚到一个类中，避免全局变量污染，方便管理与分享。

python

```
class Config:
    DATA_PATH = r'D:\test\CatVSDog\PetImages'
    BATCH_SIZE = 128
    NUM_EPOCHS = 10
    LEARNING_RATE = 1e-3
    SEED = 42
    # ...
```



### 2. 随机种子锁定 (`seed_everything`)

确保实验结果可完全复现，是学术研究与工程落地的必备操作。

python

```
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
```



### 3. 灵活的数据增强包装器 (`MapDataset`)

解决 PyTorch 原生 `random_split` 无法为不同子集分配不同 `transform` 的痛点。

python

```
class MapDataset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    # ...
```



### 4. 混合精度训练 (AMP)

利用 `autocast` 和 `GradScaler`，在不损失精度的情况下大幅提升训练效率。

python

```
with autocast():
    outputs = model(images)
    loss = criterion(outputs, labels)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```



## 📚 参考与致谢

- **预训练模型**：[Torchvision Models](https://pytorch.org/vision/stable/models.html)
- **数据集**：[Kaggle Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats)
- **混合精度训练**：[PyTorch AMP Tutorial](https://pytorch.org/docs/stable/amp.html)

## 📄 许可证

本项目采用 [MIT 许可证](https://license/)，欢迎自由使用、修改和分享。