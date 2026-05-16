"""8.3 实验: 基于深度学习的房价预测 — 两层神经网络"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID, RED_LIGHT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ===== 数据: 成都房价 8 组 =====
# 特征: 面积(m²), 房龄(年), 距市中心(km)
np.random.seed(42)
area = np.array([68, 82, 95, 110, 130, 148, 165, 192])
age = np.array([21, 16, 13, 9, 6, 4, 2, 1])
dist = np.array([18.2, 14.8, 11.5, 8.0, 5.8, 4.2, 2.8, 1.2])
base_price = 60 + 1.6 * area - 0.9 * age - 1.8 * dist
y_true = base_price + np.random.randn(8) * 5.0

X = np.column_stack([area, age, dist]).astype(np.float32)
y = y_true.astype(np.float32)

# 划分
X_train, X_test = X[:6], X[6:]
y_train_raw, y_test_raw = y[:6], y[6:]

# 归一化 (只用训练集参数)
mu_X, std_X = X_train.mean(axis=0), X_train.std(axis=0)
mu_y, std_y = y_train_raw.mean(), y_train_raw.std()

X_train_norm = (X_train - mu_X) / std_X
X_test_norm = (X_test - mu_X) / std_X
y_train = (y_train_raw - mu_y) / std_y
y_test = (y_test_raw - mu_y) / std_y

print("=" * 60)
print("训练数据 (前6组):")
print(f"{'样本':>5} {'面积':>8} {'房龄':>8} {'距离':>8} {'房价(万)':>10}")
print("-" * 42)
for i in range(6):
    print(f"{i+1:>5} {X_train[i,0]:>8.0f} {X_train[i,1]:>8.0f} {X_train[i,2]:>8.1f} {y_train_raw[i]:>10.1f}")
print(f"\n测试数据 (后2组):")
for i in range(2):
    print(f"{i+7:>5} {X_test[i,0]:>8.0f} {X_test[i,1]:>8.0f} {X_test[i,2]:>8.1f} {y_test_raw[i]:>10.1f}")
print(f"\n归一化参数: mu_y={mu_y:.2f}, std_y={std_y:.2f}")

# ===== 模型: 3 -> 50 -> 1 =====
class HouseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 50),
            nn.Tanh(),
            nn.Linear(50, 1),
        )
    def forward(self, x):
        return self.net(x)

model = HouseNet().to(device)
X_train_t = torch.from_numpy(X_train_norm).to(device)
y_train_t = torch.from_numpy(y_train).reshape(-1, 1).to(device)
X_test_t = torch.from_numpy(X_test_norm).to(device)

print(f"\n模型: 3 -> 50 -> 1, 总参数: {sum(p.numel() for p in model.parameters())}")

# 训练
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
epochs = 2000

train_losses = []
for ep in range(epochs):
    model.train()
    optimizer.zero_grad()
    pred = model(X_train_t)
    loss = criterion(pred, y_train_t)
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())
    if (ep + 1) % 500 == 0:
        print(f"  epoch {ep+1}/{epochs}, loss={loss.item():.6f}")

# 测试
model.eval()
with torch.no_grad():
    y_train_pred_norm = model(X_train_t).cpu().numpy().flatten()
    y_test_pred_norm = model(X_test_t).cpu().numpy().flatten()

# 反归一化
y_train_pred = y_train_pred_norm * std_y + mu_y
y_test_pred = y_test_pred_norm * std_y + mu_y

mse_test = np.mean((y_test_raw - y_test_pred) ** 2)

print(f"\n预测结果:")
print(f"{'样本':>5} {'真实房价':>10} {'预测房价':>10} {'误差':>10}")
print("-" * 38)
for i in range(2):
    err = abs(y_test_raw[i] - y_test_pred[i])
    print(f"{i+7:>5} {y_test_raw[i]:>10.1f} {y_test_pred[i]:>10.1f} {err:>10.1f}")

print(f"\n测试集 MSE: {mse_test:.2f}")

# 画 loss 曲线
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(train_losses, color=RED_DARK, linewidth=1)
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.set_yscale("log")
fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\housing_loss.pdf")
plt.close()

# 画预测 vs 真实
fig, ax = plt.subplots(figsize=(3.5, 3.5))
all_true = np.concatenate([y_train_raw, y_test_raw])
all_pred = np.concatenate([y_train_pred, y_test_pred])
ax.scatter(all_true[:6], all_pred[:6], c=RED_MID, s=40, label="训练集", zorder=5)
ax.scatter(all_true[6:], all_pred[6:], c=RED_DARK, s=60, marker="s", label="测试集", zorder=5)
lims = [min(all_true) - 10, max(all_true) + 10]
ax.plot(lims, lims, "--", color=RED_LIGHT, linewidth=1)
ax.set_xlabel("真实房价 (万)")
ax.set_ylabel("预测房价 (万)")
ax.legend(loc="upper left")
fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\housing_pred.pdf")
plt.close()

print("\n图已保存: figures/housing_loss.pdf, figures/housing_pred.pdf")
print(f"\nLaTeX: MSE_test={mse_test:.2f}, pred_7={y_test_pred[0]:.1f}, pred_8={y_test_pred[1]:.1f}")
