import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 设置支持中日文字体（根据系统调整）
plt.rcParams['font.sans-serif'] = ['SimHei', 'IPAexGothic']  # Windows优先SimHei，日文系统用IPAexGothic
plt.rcParams['axes.unicode_minus'] = False

# ========== 生成模拟数据 ==========
years = np.arange(2015, 2025)  # 2015-2024年
n = len(years)

# 虚构GDP增长率（真实值）：假设缓慢增长趋势+随机波动
np.random.seed(2023)
base_gdp = 0.5 + 0.1 * (years - 2015)  # 基础趋势：年均增长0.1%
actual_gdp = base_gdp + np.random.normal(0, 0.3, n)  # 添加噪声

# ========== 构建时间趋势模型 ==========
X = (years - 2015).reshape(-1, 1)  # 自变量：时间序数
model = LinearRegression()
model.fit(X, actual_gdp)

# 预测值及残差计算
predicted_gdp = model.predict(X)
residuals = actual_gdp - predicted_gdp

# ========== 绘制残差分析图 ==========
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [2, 1]})

# 子图1：实际GDP与预测趋势
ax1.plot(years, actual_gdp, 'ko-', label='实际GDP增长率', markersize=8)
ax1.plot(years, predicted_gdp, 'r--', label='线性预测趋势')
ax1.fill_between(years, actual_gdp, predicted_gdp, color='gray', alpha=0.2)
ax1.set_title('日本GDP增长率趋势与残差（2015-2024年模拟数据）', fontsize=14, pad=15)
ax1.set_ylabel('GDP增长率 (%)', fontsize=12)
ax1.legend(loc='upper left')
ax1.grid(True, linestyle='--', alpha=0.6)

# 子图2：残差图
ax2.scatter(years, residuals, color='blue', s=80, label='残差', zorder=3)
ax2.plot(years, residuals, 'b--', alpha=0.5)
ax2.axhline(0, color='gray', linestyle='--')

# 标注异常残差
max_idx = np.argmax(residuals)
min_idx = np.argmin(residuals)
ax2.annotate(f'最大残差: {residuals[max_idx]:+.2f}%', 
             xy=(years[max_idx], residuals[max_idx]),
             xytext=(years[max_idx]-0.5, residuals[max_idx]+0.15),
             arrowprops=dict(facecolor='black', arrowstyle='->'))
ax2.annotate(f'最小残差: {residuals[min_idx]:+.2f}%', 
             xy=(years[min_idx], residuals[min_idx]),
             xytext=(years[min_idx]-0.5, residuals[min_idx]-0.25),
             arrowprops=dict(facecolor='black', arrowstyle='->'))

ax2.set_xlabel('年份', fontsize=12)
ax2.set_ylabel('残差值 (%)', fontsize=12)
ax2.set_xticks(years)
ax2.set_xticklabels([f'{y}' for y in years], rotation=45)
ax2.grid(True, linestyle='--', alpha=0.6)

# 调整布局并保存
plt.tight_layout()
plt.savefig('Japan_GDP_Residuals_2015-2024.png', dpi=300, bbox_inches='tight')
plt.show()