import numpy as np
import matplotlib.pyplot as plt

# 创建网格
x = np.linspace(-5, 5, 20)
y = np.linspace(-5, 5, 20)
X, Y = np.meshgrid(x, y)

# 计算源点的散度，向量场方向指向原点
# 向量场为 (X, Y) -> 向量朝向 (0, 0)
distance = np.sqrt(X**2 + Y**2)
U = -X / distance  # 向量的 X 分量
V = -Y / distance  # 向量的 Y 分量

# 通过距离来调整箭头的长度
U = U * (1 / distance)  # 外面线长，内部线短
V = V * (1 / distance)  # 外面线长，内部线短

# 绘制向量场
plt.figure(figsize=(6, 6))
plt.quiver(X, Y, U, V, scale=20, color='r')

# 添加标题和标签
plt.title('Divergence Converging to a Point')
plt.xlabel('X')
plt.ylabel('Y')
plt.xlim(-5, 5)
plt.ylim(-5, 5)

plt.gca().set_aspect('equal', adjustable='box')
plt.grid(False)
plt.show()
