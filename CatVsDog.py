import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models, datasets
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from PIL import Image, ImageFile

# 💥 防雷补丁：Kaggle 猫狗数据集中有几张图片头部损坏，加上这句可防止 PIL 读取时崩溃！
ImageFile.LOAD_TRUNCATED_IMAGES = True


# ==========================================
# ⚙️ 核心配置区 (Hyperparameters Configuration)
# ==========================================
class Config:
    DATA_PATH = r'D:\test\CatVSDog\PetImages'  # 替换为你的真实路径
    BATCH_SIZE = 128  # 根据显存可调
    NUM_WORKERS = 4
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 10
    SEED = 42  # 随机种子，保证实验可复现
    MODEL_SAVE_PATH = 'best_catdog_resnet18.pth'


# ==========================================
# 🛠️ 实用工具箱 (Utils)
# ==========================================
def seed_everything(seed):
    """固定所有的随机种子，保证只要代码不变，每次跑出的分数绝对一模一样 (学术界必备)"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class MapDataset(Dataset):
    """
    💥 神级包装器：专门用来解决 random_split 后，无法给训练集和验证集分配不同 Transform 的痛点
    """

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        image, label = self.subset[index]
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.subset)


# ==========================================
# 🧠 训练与验证核心逻辑 (Engine)
# ==========================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """封装单次训练循环"""
    model.train()
    running_loss = 0.0

    # 接入 tqdm 进度条，极其丝滑
    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # 开启 AMP 混合精度训练 (RTX 4090 必备)
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})  # 实时更新进度条上的 loss

    return running_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    """封装验证循环"""
    model.eval()
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Validating", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        with autocast():
            outputs = model(images)

        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return 100 * correct / total


# ==========================================
# 🎬 主程序 (Main)
# ==========================================
def main():
    seed_everything(Config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 炼丹炉点火完毕！当前使用引擎: {str(device).upper()}")

    # 1. 极其严谨的双套滤镜 (训练集要花哨，验证集要原汁原味)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # 加入随机裁剪更防过拟合
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),  # 验证集：只取中心最清晰的部分
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. 巧妙劈开数据集并分配专属滤镜
    print("📂 正在加载与切分数据集...")
    base_dataset = datasets.ImageFolder(root=Config.DATA_PATH, transform=None)  # 先不加滤镜

    train_size = int(0.8 * len(base_dataset))
    val_size = len(base_dataset) - train_size
    train_subset, val_subset = random_split(base_dataset, [train_size, val_size])

    # 用自定义包装器，给两份卷子打上不同的滤镜
    train_dataset = MapDataset(train_subset, transform=train_transform)
    val_dataset = MapDataset(val_subset, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS,
                            pin_memory=True)

    # 3. 召唤模型 (微调 ResNet18)
    print("🧠 正在构建模型架构...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    # 4. 配置教练组
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=Config.LEARNING_RATE)
    scaler = GradScaler()

    # 5. 正式炼丹
    print("\n⚔️ 开始工业级炼丹流程...")
    best_acc = 0.0  # 记录历史最高分

    for epoch in range(Config.CONFIG_NUM_EPOCHS if hasattr(Config, 'CONFIG_NUM_EPOCHS') else Config.NUM_EPOCHS):
        start_time = time.time()

        # 模块化调用
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_acc = validate(model, val_loader, device)

        epoch_time = time.time() - start_time
        print(
            f"Epoch [{epoch + 1}/{Config.NUM_EPOCHS}] | 耗时: {epoch_time:.0f}s | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # 💥 工业级必杀技：只保存最高分的那一次模型！
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
            print(f"   🌟 发现新最高分！模型已成功保存至 {Config.MODEL_SAVE_PATH}")

    print(f"\n🎉 炼丹全部结束！历史最高准确率为: {best_acc:.2f}%")


if __name__ == '__main__':
    main()