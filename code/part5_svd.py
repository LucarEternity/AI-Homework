"""5.4 实验：ResNet18 权重矩阵 SVD 压缩"""
import torch
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID, RED_LIGHT

print("加载 ResNet18 预训练模型...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
W = model.fc.weight.detach().cpu().numpy()  # shape: (1000, 512)

print(f"全连接层权重矩阵形状: {W.shape}")
print(f"矩阵秩: {np.linalg.matrix_rank(W)}")

# ===== SVD =====
print("\n执行 SVD...")
U, S, Vt = np.linalg.svd(W, full_matrices=False)
r = len(S)

print(f"奇异值数量: {r}")
print(f"最大奇异值: {S[0]:.4f}")
print(f"最小奇异值: {S[-1]:.6f}")

# ===== 累计能量 =====
sigma_sq = S ** 2
total_energy = sigma_sq.sum()
E = np.cumsum(sigma_sq) / total_energy

ks = [10, 20, 30, 50, 80, 100, 200, 300, 400, 512]
print(f"\n累计能量比例:")
for k in ks:
    print(f"   k={k:>4d}: E(k)={E[k-1]:.6f}")

E50 = E[49]
print(f"\nk=50 时能量保留比例: E(50) = {E50:.6f} ({E50*100:.2f}%)")

# ===== 低秩近似 =====
def low_rank_approx(U, S, Vt, k):
    Uk = U[:, :k]
    Sk = np.diag(S[:k])
    Vk_t = Vt[:k, :]
    return Uk @ Sk @ Vk_t

def compute_stats(W, Wk, k):
    orig_params = W.shape[0] * W.shape[1]
    approx_params = k * (W.shape[0] + W.shape[1])
    comp_rate = orig_params / approx_params
    frob_error = np.linalg.norm(W - Wk, "fro") / np.linalg.norm(W, "fro")
    return orig_params, approx_params, comp_rate, frob_error

print(f"\n压缩结果:")
print(f"{'k':>6} {'原参数量':>10} {'压缩参数量':>10} {'压缩率':>8} {'相对误差':>10}")
print("-" * 55)
for k in [20, 50, 100]:
    Wk = low_rank_approx(U, S, Vt, k)
    orig, approx, rate, err = compute_stats(W, Wk, k)
    print(f"{k:>6} {orig:>10} {approx:>10} {rate:>8.2f}x {err:>10.6f}")

# ===== 绘制能量曲线 =====
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(range(1, len(E) + 1), E, color=RED_DARK, linewidth=1.5)
ax.axvline(x=50, color=RED_MID, linestyle="--", linewidth=0.8)
ax.axhline(y=E50, color=RED_MID, linestyle="--", linewidth=0.8)
ax.plot(50, E50, "o", color=RED_MID, markersize=5)
ax.annotate(f"k=50\nE={E50:.4f}", (50, E50),
            textcoords="offset points", xytext=(8, -15), fontsize=8, color=RED_MID)
ax.set_xlabel("k")
ax.set_ylabel("E(k)")
ax.set_xlim(0, len(E))
ax.set_ylim(0, 1.02)
fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\svd_energy.pdf")
plt.close()
print("\n图已保存: figures/svd_energy.pdf")
