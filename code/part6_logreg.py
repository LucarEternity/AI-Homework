"""6.4 对数回归模型 — 用户活跃行为分析"""
import numpy as np

# 表 6-8 数据
x = np.array([5, 10, 20, 40, 60, 90])      # 使用时长 (min)
y = np.array([2.3, 3.2, 4.4, 5.1, 5.7, 6.1])  # 活跃行为数

# 对数回归: y = a + b * ln x
X_log = np.log(x)
coeffs = np.polyfit(X_log, y, 1)
b = coeffs[0]
a = coeffs[1]

print("=" * 50)
print("对数回归模型: y = a + b * ln x")
print(f"   a = {a:.4f}")
print(f"   b = {b:.4f}")
print(f"   y = {a:.4f} + {b:.4f} * ln x")

# 预测值
y_pred = a + b * X_log

# R²
ss_res = np.sum((y - y_pred)**2)
ss_tot = np.sum((y - np.mean(y))**2)
r2 = 1 - ss_res / ss_tot

print(f"\n拟合结果:")
print(f"{'用户':>5} {'x':>8} {'y_obs':>8} {'y_pred':>8} {'误差':>8}")
print("-" * 42)
for i in range(len(x)):
    print(f"{i+1:>5} {x[i]:>8} {y[i]:>8.2f} {y_pred[i]:>8.4f} {abs(y[i]-y_pred[i]):>8.4f}")

print(f"\n   R² = {r2:.6f}")

print(f"\nLaTeX: a={a:.4f}, b={b:.4f}")
