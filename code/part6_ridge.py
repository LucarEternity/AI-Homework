"""6.4 实验：岭回归正则化参数 λ 影响分析"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID, RED_LIGHT

# 生成 8 组成都房价数据: [面积(m²), 房龄(年), 距市中心(km)]
np.random.seed(42)
n = 8
area = np.array([62, 78, 91, 105, 120, 145, 160, 188])
age = np.array([22, 17, 14, 10, 7, 5, 3, 1])
dist = np.array([17.5, 14.2, 11.0, 8.5, 6.2, 4.8, 3.1, 1.5])
# 真实房价 (万) = 基础项 + 面积 × 1.2 - 房龄 × 0.8 - 距离 × 1.5 + 噪声
base = 80 + 1.2 * area - 0.8 * age - 1.5 * dist
np.random.seed(42)
y = base + np.random.randn(n) * 6.0

X = np.column_stack([area, age, dist])

print("=" * 60)
print("成都房价数据 (8 组)")
print(f"{'样本':>5} {'面积(m²)':>10} {'房龄(年)':>10} {'距市中心(km)':>12} {'房价(万)':>10}")
print("-" * 50)
for i in range(n):
    print(f"{i+1:>5} {area[i]:>10} {age[i]:>10} {dist[i]:>12.1f} {y[i]:>10.1f}")

# 标准化
scaler_X = StandardScaler()
X_train_raw, X_test_raw = X[:6], X[6:]
y_train, y_test = y[:6], y[6:]
X_train = scaler_X.fit_transform(X_train_raw)
X_test = scaler_X.transform(X_test_raw)

# 岭回归
lambdas = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
results = []

for lam in lambdas:
    ridge = Ridge(alpha=lam, fit_intercept=True)
    ridge.fit(X_train, y_train)
    coef = ridge.coef_
    intercept = ridge.intercept_
    y_train_pred = ridge.predict(X_train)
    y_test_pred = ridge.predict(X_test)
    mse_train = np.mean((y_train - y_train_pred) ** 2)
    mse_test = np.mean((y_test - y_test_pred) ** 2)
    results.append((lam, coef, intercept, mse_train, mse_test))
    print(f"\nlambda={lam:>5.1f}:")
    print(f"   系数: {coef}")
    print(f"   截距: {intercept:.4f}")
    print(f"   MSETrain={mse_train:.4f}, MSETest={mse_test:.4f}")

# 绘图
fig, ax = plt.subplots(figsize=(5, 3.5))
mse_train_vals = [r[3] for r in results]
mse_test_vals = [r[4] for r in results]

ax.semilogx(lambdas, mse_train_vals, "o-", color=RED_DARK, linewidth=1.5, markersize=5)
ax.semilogx(lambdas, mse_test_vals, "s--", color=RED_MID, linewidth=1.5, markersize=5)
ax.set_xlabel("lambda")
ax.set_ylabel("MSE")
ax.legend(["训练集", "测试集"], loc="upper left")
fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\ridge_analysis.pdf")
plt.close()
print("\n图已保存: figures/ridge_analysis.pdf")

# LaTeX 数据
print(f"\nLaTeX data:")
for r in results:
    print(f"  lambda={r[0]:.1f}, MSETrain={r[3]:.4f}, MSETest={r[4]:.4f}")
