"""7.4 实验1: MNIST 图像分类架构对比 FCN / LeNet-5 / SimpleResNet"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import numpy as np
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID, RED_LIGHT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ===== 数据 =====
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
mnist_root = r"D:\python\gpugpugpu\.venv\etc\jupyter\data"
train_set = datasets.MNIST(root=mnist_root, train=True, download=False, transform=transform)
test_set = datasets.MNIST(root=mnist_root, train=False, download=False, transform=transform)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

# ===== 模型定义 =====
class FCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
    def forward(self, x):
        return self.fc(x)

class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 6, 5),
            nn.ReLU(),
            nn.AvgPool2d(2, 2),
            nn.Conv2d(6, 16, 5),
            nn.ReLU(),
            nn.AvgPool2d(2, 2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )
    def forward(self, x):
        return self.fc(self.conv(x))

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)

class SimpleResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(1, 32, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(32)
        self.block1 = ResidualBlock(32)
        self.block2 = ResidualBlock(32)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)
    def forward(self, x):
        out = F.relu(self.bn_in(self.conv_in(x)))
        out = self.block1(out)
        out = self.block2(out)
        out = self.pool(out)
        out = out.view(out.size(0), -1)
        return self.fc(out)

# ===== 训练/评估 =====
def train_one_epoch(model, loader, opt, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total

# ===== 训练三个模型 =====
models = {
    "FCN": FCN().to(device),
    "LeNet-5": LeNet5().to(device),
    "SimpleResNet": SimpleResNet().to(device),
}

criterion = nn.CrossEntropyLoss()
epochs = 5
results = {}

for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"  训练 {name}")
    print(f"{'='*50}")
    params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {params:,}")
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    history = {"train_loss": [], "train_acc": [], "test_acc": []}

    t0 = time.time()
    for ep in range(epochs):
        tloss, tacc = train_one_epoch(model, train_loader, opt, criterion)
        _, test_acc = evaluate(model, test_loader, criterion)
        history["train_loss"].append(tloss)
        history["train_acc"].append(tacc)
        history["test_acc"].append(test_acc)
        print(f"  Epoch {ep+1}: loss={tloss:.4f}, train_acc={tacc:.4f}, test_acc={test_acc:.4f}")

    train_time = time.time() - t0
    _, final_test_acc = evaluate(model, test_loader, criterion)
    print(f"  训练时间: {train_time:.1f}s, 最终测试准确率: {final_test_acc:.4f}")
    results[name] = {
        "history": history,
        "train_time": train_time,
        "test_acc": final_test_acc,
        "params": params,
    }

# ===== 汇总 =====
print(f"\n{'='*50}")
print("  汇总结果")
print(f"{'='*50}")
print(f"{'模型':>12} {'参数量':>10} {'测试准确率':>12} {'训练时间':>10}")
print("-" * 50)
for name, r in results.items():
    print(f"{name:>12} {r['params']:>10,} {r['test_acc']:>11.4f} {r['train_time']:>9.1f}s")

# ===== 绘图：准确率对比 =====
fig, ax = plt.subplots(figsize=(5, 3.5))
for name, color in [("FCN", RED_LIGHT), ("LeNet-5", RED_MID), ("SimpleResNet", RED_DARK)]:
    r = results[name]
    ep = range(1, len(r["history"]["test_acc"]) + 1)
    ax.plot(ep, r["history"]["test_acc"], "o-", color=color, linewidth=1.5, markersize=5, label=name)
ax.set_xlabel("Epoch")
ax.set_ylabel("测试准确率")
ax.legend(loc="lower right")
ax.set_ylim(0.7, 1.01)
fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\mnist_accuracy.pdf")
plt.close()
print("\n图已保存: figures/mnist_accuracy.pdf")

# LaTeX 数据
print(f"\nLaTeX data:")
for name, r in results.items():
    print(f"  {name}: acc={r['test_acc']:.4f}, time={r['train_time']:.1f}s, params={r['params']:,}")
