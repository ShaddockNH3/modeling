import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# 定义横坐标
x = np.linspace(1, 8, 200)  # 增加数据点数量，让第一条曲线更连续

# 生成真实数据（散点）
noise_std = 0.3  # 进一步降低噪声标准差，使真实数据更集中
real_data = 10 + noise_std * np.random.randn(len(x))

# 生成不引入正则化的 CNN 算法模型曲线（方差较大的平稳曲线）
cnn_no_reg_std = 1.2  # 调整标准差以控制波动
cnn_no_reg = 9 + cnn_no_reg_std * np.random.randn(len(x))
# 对不引入正则化的 CNN 曲线进行平滑处理
window_size = 15
cnn_no_reg = np.convolve(cnn_no_reg, np.ones(window_size)/window_size, mode='same')

# 生成引入正则化的 CNN 算法模型曲线（方差较小，拟合效果更好）
cnn_with_reg_std = 0.2  # 较小的标准差体现小方差
cnn_with_reg = 9.5 + cnn_with_reg_std * np.random.randn(len(x))
# 对引入正则化的 CNN 曲线进行平滑处理
cnn_with_reg = np.convolve(cnn_with_reg, np.ones(window_size)/window_size, mode='same')

# 生成传统方法（多元线性规划等）建模曲线（锯齿状）
traditional_method = np.zeros(len(x))
for i in range(len(x)):
    traditional_method[i] = 7 + (-1)**round(i/5) * 2 + 1.2 * np.random.randn()

# 设置图像大小
plt.figure(figsize=(10, 6))

# 绘制真实数据（散点）
plt.scatter(x, real_data, s=10, c='b', label='Real Data')

# 绘制不引入正则化的 CNN 算法模型曲线
plt.plot(x, cnn_no_reg, '-g', linewidth=1.5, label='CNN without Regularization')

# 绘制引入正则化的 CNN 算法模型曲线
plt.plot(x, cnn_with_reg, '-r', linewidth=2, label='CNN with Regularization')

# 绘制传统方法建模曲线
plt.plot(x, traditional_method, '-m', linewidth=1, label='Traditional Method')

# 添加图例
plt.legend(loc='lower right', fontsize=12)
# plt.legend(loc='upper left', bbox_to_anchor=(1, 0.5), fontsize=12, title="Climate Types", title_fontsize='13', shadow=True, framealpha=0.8)

# 添加标题和坐标轴标签
plt.title('Comparison of Different Modeling Fitting Effects', fontsize=16)
plt.xlabel('Problems (1 - 8)', fontsize=14)
plt.ylabel('Fitting Results', fontsize=14)

# 设置坐标轴范围和刻度
plt.xlim([0.8, 8.2])
plt.xticks(np.arange(1, 9))
plt.grid(True, linestyle='--')

# 添加阴影区域表示误差范围
# 对于引入正则化的 CNN 曲线添加阴影
confidence = 0.95
z = norm.ppf((1 + confidence)/2)
upper_bound = cnn_with_reg + z * cnn_with_reg_std
lower_bound = cnn_with_reg - z * cnn_with_reg_std
plt.fill_between(x, lower_bound, upper_bound, color='r', alpha=0.1)

plt.show()