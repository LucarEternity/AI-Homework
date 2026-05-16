"""6.4 开普勒第三定律回归分析"""
import numpy as np

# 原始数据: 半长轴 a (10^10 m), 周期 T (年)
a = np.array([5.79, 10.8, 15.0, 22.8, 77.8, 143.0, 287.0, 450.0])
T = np.array([0.241, 0.615, 1.00, 1.88, 11.9, 29.5, 84.0, 165.0])
planets = ["水星", "金星", "地球", "火星", "木星", "土星", "天王星", "海王星"]

# 线性化: ln T = ln k + n ln a
X = np.log(a)
Y = np.log(T)

# 线性回归 Y = b + n*X, b = ln k
coeffs = np.polyfit(X, Y, 1)
n = coeffs[0]
b = coeffs[1]
k = np.exp(b)

print("=" * 50)
print("开普勒第三定律: T = k * a^n")
print(f"   n (指数)  = {n:.6f}")
print(f"   ln k       = {b:.6f}")
print(f"   k (系数)   = {k:.6f}")
print(f"   T = {k:.4f} * a^{n:.4f}")

# 验证
print(f"\n理论与观测对比:")
print(f"{'行星':>5} {'a':>8} {'T_obs':>8} {'T_pred':>8} {'误差':>8}")
print("-" * 45)
T_pred = k * a**n
for i, name in enumerate(planets):
    err_pct = abs(T_pred[i] - T[i]) / T[i] * 100
    print(f"{name:>5} {a[i]:>8.2f} {T[i]:>8.3f} {T_pred[i]:>8.3f} {err_pct:>7.2f}%")

# R²
ss_res = np.sum((T - T_pred)**2)
ss_tot = np.sum((T - np.mean(T))**2)
r2 = 1 - ss_res / ss_tot
print(f"\n   R² = {r2:.6f}")

# 与理论值比较
print(f"\n理论值 n = 1.5 (T² ∝ a³ → T ∝ a^{3/2})")
print(f"估计值 n = {n:.4f}")
print(f"偏差: {abs(n - 1.5) / 1.5 * 100:.2f}%")

print(f"\nLaTeX: n={n:.4f}, k={k:.4f}")
