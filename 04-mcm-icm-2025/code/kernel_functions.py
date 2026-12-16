
import numpy as np
import matplotlib.pyplot as plt

# 定义高斯核函数
def gaussian_kernel(x, sigma=1.0):
    return np.exp(-(x**2) / (2 * sigma**2))

# 生成 x 轴数据
x = np.linspace(-5, 5, 1000)

# 计算核函数值
y = gaussian_kernel(x)

# 绘制图形
plt.figure(figsize=(8, 6))
plt.plot(x, y, label=r'Gaussian Kernel ($\sigma=1$)')
plt.title('Gaussian Kernel Function')
plt.xlabel('x')
plt.ylabel('K(x)')
plt.legend()
plt.grid(True)
plt.show()