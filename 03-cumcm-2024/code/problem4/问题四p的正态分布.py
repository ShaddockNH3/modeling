import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import norm

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']  # 用于显示中文标签
rcParams['axes.unicode_minus'] = False  # 用于正常显示负号

# 设定均值和标准差
mean = 0.1
std_dev = 0.06269088936839551

# 生成x值范围
x = np.linspace(mean - 4*std_dev, mean + 4*std_dev, 1000)

# 生成对应的y值 (概率密度)
y = norm.pdf(x, mean, std_dev)

# 创建图形
plt.figure(figsize=(10, 6))
plt.plot(x, y, label='正态分布')
plt.fill_between(x, y, where=(x >= mean - std_dev) & (x <= mean + std_dev), color='skyblue', alpha=0.5, label='±1σ区间')

# 添加标题和标签
plt.title('p值的正态分布图', fontsize=16)
plt.xlabel('p值', fontsize=14)
plt.ylabel('概率密度', fontsize=14)
plt.axvline(mean, color='red', linestyle='--', label='均值')

# 显示图例
plt.legend(loc='upper left')

# 显示图形
plt.show()
