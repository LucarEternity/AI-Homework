"""9.4 题3: PINNs 求解 Burgers 方程 u_t + u u_x = nu * u_xx"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID, RED_LIGHT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ===== 方程: u_t + u u_x = nu u_xx, x in [-1,1], t in [0,1] =====
# u(0,x) = -sin(pi*x), u(t,-1)=u(t,1)=0
# nu = 0.01 / pi (Raissi 2019)

nu = 0.01 / np.pi

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))

model = PINN().to(device)

n_pde = 500
n_ic = 200
n_bc = 200

print("训练 Burgers PINNs (Adam) ...")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5000):
    # PDE: u_t + u u_x = nu u_xx
    x_pde = (torch.rand(n_pde, 1, device=device) * 2 - 1).requires_grad_(True)
    t_pde = torch.rand(n_pde, 1, device=device).requires_grad_(True)
    u = model(x_pde, t_pde)
    u_t = torch.autograd.grad(u.sum(), t_pde, create_graph=True)[0]
    u_x = torch.autograd.grad(u.sum(), x_pde, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x_pde, create_graph=True)[0]
    pde_loss = torch.mean((u_t + u * u_x - nu * u_xx)**2)

    # IC: u(0,x) = -sin(pi*x)
    x_ic = (torch.rand(n_ic, 1, device=device) * 2 - 1)
    t_ic = torch.zeros(n_ic, 1, device=device)
    u_ic = model(x_ic, t_ic)
    ic_loss = torch.mean((u_ic + torch.sin(np.pi * x_ic))**2)

    # BC: u(t,-1)=u(t,1)=0
    t_bc = torch.rand(n_bc, 1, device=device)
    x_bc_l = -torch.ones(n_bc, 1, device=device)
    x_bc_r = torch.ones(n_bc, 1, device=device)
    bc_loss = torch.mean(model(x_bc_l, t_bc)**2) + torch.mean(model(x_bc_r, t_bc)**2)

    loss = pde_loss + ic_loss + bc_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 1000 == 0:
        print(f"  epoch {epoch+1}: pde={pde_loss.item():.2e}, ic={ic_loss.item():.2e}, bc={bc_loss.item():.2e}")

# LBFGS 精调
print("LBFGS 精调 ...")
lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.3, max_iter=20)

def closure():
    lbfgs.zero_grad()
    x_pde = (torch.rand(n_pde, 1, device=device) * 2 - 1).requires_grad_(True)
    t_pde = torch.rand(n_pde, 1, device=device).requires_grad_(True)
    u = model(x_pde, t_pde)
    u_t = torch.autograd.grad(u.sum(), t_pde, create_graph=True)[0]
    u_x = torch.autograd.grad(u.sum(), x_pde, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x_pde, create_graph=True)[0]
    pde_loss = torch.mean((u_t + u * u_x - nu * u_xx)**2)

    x_ic = (torch.rand(n_ic, 1, device=device) * 2 - 1)
    ic_loss = torch.mean((model(x_ic, torch.zeros(n_ic, 1, device=device)) + torch.sin(np.pi * x_ic))**2)

    t_bc = torch.rand(n_bc, 1, device=device)
    bc_loss = torch.mean(model(-torch.ones(n_bc, 1, device=device), t_bc)**2)
    bc_loss += torch.mean(model(torch.ones(n_bc, 1, device=device), t_bc)**2)

    loss = pde_loss + ic_loss + bc_loss
    loss.backward()
    return loss

for _ in range(100):
    lbfgs.step(closure)

print("PINNs 完成")

# 评估
nx, nt = 100, 50
x_test = torch.linspace(-1, 1, nx).view(-1, 1).to(device)
t_test = torch.linspace(0, 1, nt).view(-1, 1).to(device)
X, T = np.meshgrid(x_test.cpu().numpy(), t_test.cpu().numpy())

u_pred = np.zeros((nt, nx))
for i, ti in enumerate(t_test):
    with torch.no_grad():
        u_pred[i, :] = model(x_test, ti.repeat(nx, 1)).cpu().numpy().flatten()

# ===== 绘图 =====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))

# 左: 热力图
im = ax1.pcolormesh(X, T, u_pred, cmap="RdBu_r", shading="auto")
ax1.set_xlabel("x"); ax1.set_ylabel("t")
plt.colorbar(im, ax=ax1)

# 右: 各时刻切片
t_slices = [0.0, 0.25, 0.5, 0.75, 1.0]
colors = [RED_LIGHT, "#E8948A", RED_MID, "#B54036", RED_DARK]
for ti, c in zip(t_slices, colors):
    idx = int(ti * (nt - 1)) if ti < 1.0 else nt - 1
    ax2.plot(x_test.cpu(), u_pred[idx], color=c, linewidth=1.5, label=f"t={ti:.2f}")
ax2.set_xlabel("x"); ax2.set_ylabel("u(t,x)")
ax2.legend(loc="lower right", fontsize=8)

fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\pinn_burgers.pdf")
plt.close()
print("图已保存: figures/pinn_burgers.pdf")

# PDE 残差
x_r = (torch.rand(1000, 1, device=device) * 2 - 1).requires_grad_(True)
t_r = torch.rand(1000, 1, device=device).requires_grad_(True)
u_r = model(x_r, t_r)
u_t_r = torch.autograd.grad(u_r.sum(), t_r, create_graph=True)[0]
u_x_r = torch.autograd.grad(u_r.sum(), x_r, create_graph=True)[0]
u_xx_r = torch.autograd.grad(u_x_r.sum(), x_r, create_graph=True)[0]
residual = (u_t_r + u_r * u_x_r - nu * u_xx_r).abs().mean().detach().cpu().item()
print(f"PDE 残差均值: {residual:.6f}")
print(f"\nLaTeX: residual={residual:.6f}")
