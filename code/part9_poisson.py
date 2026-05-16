"""9.4 题1: FDM vs PINNs 求解一维 Poisson 方程"""
import torch
import torch.nn as nn
import numpy as np
import time
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID, RED_LIGHT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ===== 方程: -u''(x) = f(x), f(x) = pi^2 * sin(pi*x), x in [0,1], u(0)=u(1)=0 =====
def exact_solution(x):
    return np.sin(np.pi * x)

def f_func(x):
    return np.pi**2 * np.sin(np.pi * x)

# ===== FDM 求解 =====
print("=" * 50)
print("FDM 求解 Poisson 方程")
N = 100
a, b = 0.0, 1.0
h = (b - a) / (N - 1)
x_fdm = np.linspace(a, b, N)

t0 = time.time()
A = np.zeros((N-2, N-2))
for i in range(N-2):
    A[i, i] = 2 / h**2
    if i > 0:
        A[i, i-1] = -1 / h**2
    if i < N-3:
        A[i, i+1] = -1 / h**2

rhs = f_func(x_fdm[1:-1])
u_fdm_interior = np.linalg.solve(A, rhs)
u_fdm = np.concatenate([[0.0], u_fdm_interior, [0.0]])
fdm_time = time.time() - t0
print(f"  网格点: {N}, 运行时间: {fdm_time:.4f}s")

# ===== PINNs =====
print("\nPINNs 求解 Poisson 方程")
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x)

model = PINN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 训练点
n_int = 100  # 内部点
n_bc = 2     # 边界点

t0 = time.time()
for epoch in range(5000):
    # 内部点
    x_int = torch.rand(n_int, 1, device=device, requires_grad=True)
    u_int = model(x_int)
    u_xx = torch.autograd.grad(u_int.sum(), x_int, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_xx.sum(), x_int, create_graph=True)[0]
    rhs_val = torch.tensor(f_func(x_int.detach().cpu().numpy()), dtype=torch.float32, device=device).view(-1, 1)
    pde_loss = torch.mean((u_xx + rhs_val)**2)

    # 边界损失
    x_bc = torch.tensor([[a], [b]], device=device)
    u_bc = model(x_bc)
    bc_loss = torch.mean(u_bc**2)

    loss = pde_loss + bc_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 1000 == 0:
        print(f"  epoch {epoch+1}: pde_loss={pde_loss.item():.6e}, bc_loss={bc_loss.item():.6e}")

pinn_time = time.time() - t0

# LBFGS 精调
lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.3, max_iter=20)
def closure():
    lbfgs.zero_grad()
    x_int = torch.rand(n_int, 1, device=device, requires_grad=True)
    u_int = model(x_int)
    u_xx = torch.autograd.grad(u_int.sum(), x_int, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_xx.sum(), x_int, create_graph=True)[0]
    rhs_val = torch.tensor(f_func(x_int.detach().cpu().numpy()), dtype=torch.float32, device=device).view(-1, 1)
    pde_loss = torch.mean((u_xx + rhs_val)**2)
    x_bc = torch.tensor([[a], [b]], device=device)
    u_bc = model(x_bc)
    bc_loss = torch.mean(u_bc**2)
    loss = pde_loss + bc_loss
    loss.backward()
    return loss

for _ in range(100):
    lbfgs.step(closure)

pinn_time = time.time() - t0
print(f"  PINNs 训练时间: {pinn_time:.1f}s")

# 预测
x_test = torch.linspace(0, 1, 200).view(-1, 1).to(device)
with torch.no_grad():
    u_pinn = model(x_test).cpu().numpy().flatten()
x_test = x_test.cpu().numpy().flatten()

# 误差
u_exact_test = exact_solution(x_test)
mse_fdm = np.mean((u_fdm - exact_solution(x_fdm))**2)
mse_pinn = np.mean((u_pinn - exact_solution(x_test))**2)
print(f"\n  误差: MSE_FDM={mse_fdm:.2e}, MSE_PINN={mse_pinn:.2e}")
print(f"  时间: FDM={fdm_time:.4f}s, PINNs={pinn_time:.1f}s")

# ===== 绘图 =====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))

# 左: 三解对比
ax1.plot(x_test, exact_solution(x_test), "-", color="black", linewidth=2, label="解析解")
ax1.plot(x_fdm, u_fdm, "--", color=RED_MID, linewidth=1.5, label="FDM")
ax1.plot(x_test, u_pinn, ":", color=RED_DARK, linewidth=1.5, label="PINNs")
ax1.set_xlabel("x")
ax1.set_ylabel("u(x)")
ax1.legend(loc="upper right")

# 右: 误差
ax2.semilogy(x_fdm, np.abs(u_fdm - exact_solution(x_fdm)), color=RED_MID, linewidth=1, label="FDM")
ax2.semilogy(x_test, np.abs(u_pinn - exact_solution(x_test)), color=RED_DARK, linewidth=1, label="PINNs")
ax2.set_xlabel("x")
ax2.set_ylabel("|误差|")
ax2.legend(loc="upper right")

fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\pinn_poisson.pdf")
plt.close()
print("\n图已保存: figures/pinn_poisson.pdf")

print(f"\nLaTeX: MSE_FDM={mse_fdm:.2e}, MSE_PINN={mse_pinn:.2e}, T_FDM={fdm_time:.4f}s, T_PINN={pinn_time:.1f}s")
