"""9.4 题2: PINNs 求解热传导方程 u_t = u_xx"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID, RED_LIGHT, RED_BG

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ===== 方程: u_t = u_xx, x in [-1,1], t in [0,1] =====
# u(0,x) = -sin(pi*x), u(t,-1)=u(t,1)=0
# 解析解: u(t,x) = -exp(-pi^2 * t) * sin(pi * x)

def exact(t, x):
    return -np.exp(-np.pi**2 * t) * np.sin(np.pi * x)

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))

model = PINN().to(device)

# 训练点
n_pde = 200
n_ic = 100
n_bc = 100

print("训练热传导 PINNs ...")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(3000):
    # PDE 残差: u_t - u_xx = 0
    x_pde = (torch.rand(n_pde, 1, device=device) * 2 - 1).requires_grad_(True)
    t_pde = torch.rand(n_pde, 1, device=device).requires_grad_(True)
    u = model(x_pde, t_pde)
    u_t = torch.autograd.grad(u.sum(), t_pde, create_graph=True)[0]
    u_x = torch.autograd.grad(u.sum(), x_pde, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x_pde, create_graph=True)[0]
    pde_loss = torch.mean((u_t - u_xx)**2)

    # 初始条件: u(0,x) = -sin(pi*x)
    x_ic = (torch.rand(n_ic, 1, device=device) * 2 - 1)
    t_ic = torch.zeros(n_ic, 1, device=device)
    u_ic = model(x_ic, t_ic)
    target_ic = -torch.sin(np.pi * x_ic)
    ic_loss = torch.mean((u_ic - target_ic)**2)

    # 边界条件: u(t,-1)=u(t,1)=0
    t_bc = torch.rand(n_bc, 1, device=device)
    x_bc1 = -torch.ones(n_bc, 1, device=device)
    x_bc2 = torch.ones(n_bc, 1, device=device)
    bc_loss = torch.mean(model(x_bc1, t_bc)**2) + torch.mean(model(x_bc2, t_bc)**2)

    loss = pde_loss + ic_loss + bc_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 500 == 0:
        print(f"  epoch {epoch+1}: pde={pde_loss.item():.2e}, ic={ic_loss.item():.2e}, bc={bc_loss.item():.2e}")

print("PINNs 完成")

# 评估
nx, nt = 100, 50
x_test = torch.linspace(-1, 1, nx).view(-1, 1).to(device)
t_test = torch.linspace(0, 1, nt).view(-1, 1).to(device)
X, T = np.meshgrid(x_test.cpu().numpy(), t_test.cpu().numpy())

u_pred = np.zeros((nt, nx))
for i, ti in enumerate(t_test):
    xi = x_test.repeat(1, 1)
    ti_rep = ti.repeat(nx, 1)
    with torch.no_grad():
        u_pred[i, :] = model(xi, ti_rep).cpu().numpy().flatten()

u_exact = exact(T.reshape(-1, 1), X.reshape(-1, 1)).reshape(nt, nx)

# 误差
mse = np.mean((u_pred - u_exact)**2)
print(f"MSE: {mse:.2e}")

# ===== 绘图 =====
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))

# 左: PINNs 解
im1 = axes[0].pcolormesh(X, T, u_pred, cmap="Reds", shading="auto")
axes[0].set_xlabel("x"); axes[0].set_ylabel("t")
plt.colorbar(im1, ax=axes[0])

# 中: 解析解
im2 = axes[1].pcolormesh(X, T, u_exact, cmap="Reds", shading="auto")
axes[1].set_xlabel("x"); axes[1].set_ylabel("t")
plt.colorbar(im2, ax=axes[1])

# 右: 各时刻切片
t_slices = [0.0, 0.2, 0.5, 1.0]
colors = [RED_LIGHT, "#E8948A", RED_MID, RED_DARK]
for ti, c in zip(t_slices, colors):
    idx = int(ti * (nt - 1))
    axes[2].plot(x_test.cpu(), u_pred[idx], color=c, linewidth=1.5, label=f"t={ti:.1f}")
    axes[2].plot(x_test.cpu(), exact(ti, x_test.cpu()), "--", color=c, alpha=0.5, linewidth=1)
axes[2].set_xlabel("x"); axes[2].set_ylabel("u(t,x)")
axes[2].legend(loc="lower right", fontsize=8)

fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\pinn_heat.pdf")
plt.close()
print("图已保存: figures/pinn_heat.pdf")

print(f"\nLaTeX: MSE={mse:.2e}")
