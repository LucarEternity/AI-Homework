"""5.4 马尔可夫链 — 共享单车系统分析"""
import numpy as np

P = np.array([
    [0.6, 0.3, 0.1],
    [0.2, 0.5, 0.3],
    [0.1, 0.4, 0.5],
])

pi0 = np.array([1.0, 0.0, 0.0])

# ===== 1. 两天后分布 =====
pi2 = pi0 @ np.linalg.matrix_power(P, 2)
print("=" * 50)
print("1. 两天后站点分布: pi2 = pi0 @ P^2")
print(f"   站点1 (市中心): {pi2[0]:.4f}")
print(f"   站点2 (大学校园): {pi2[1]:.4f}")
print(f"   站点3 (居民区):   {pi2[2]:.4f}")

# ===== 2. 稳态分布 =====
A = np.vstack([(P.T - np.eye(3))[:2], np.ones(3)])
b = np.array([0, 0, 1])
pi_steady = np.linalg.solve(A.T @ A, A.T @ b)
print("\n2. 稳态分布: pi @ P = pi, sum(pi) = 1")
print(f"   站点1 (市中心): {pi_steady[0]:.4f}  ({pi_steady[0]*100:.1f}%)")
print(f"   站点2 (大学校园): {pi_steady[1]:.4f}  ({pi_steady[1]*100:.1f}%)")
print(f"   站点3 (居民区):   {pi_steady[2]:.4f}  ({pi_steady[2]*100:.1f}%)")

# 验证
err = np.linalg.norm(pi_steady @ P - pi_steady)
print(f"\n   验证误差 ‖πP - π‖ = {err:.2e}")

# ===== 3. 输出 LaTeX 可用数值 =====
print("\n" + "=" * 50)
print("LaTeX 数据:")
print(f"pi2_1={pi2[0]:.4f}, pi2_2={pi2[1]:.4f}, pi2_3={pi2[2]:.4f}")
print(f"steady_1={pi_steady[0]:.4f}, steady_2={pi_steady[1]:.4f}, steady_3={pi_steady[2]:.4f}")
