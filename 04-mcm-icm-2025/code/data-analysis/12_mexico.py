import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

# 定义影响因子的字典
climate_factors = {
    "tropical_rainforest": {"hardness": 1.1, "wear_coefficient": 0.2, "rebound_coefficient": 0.9},
    "tropical_grassland": {"hardness": 1.0, "wear_coefficient": 0.25, "rebound_coefficient": 0.85},
    "tropical_desert": {"hardness": 0.9, "wear_coefficient": 0.3, "rebound_coefficient": 0.8}
}

landform_factors = {
    "tropical_desert": {"hardness": 0.9, "wear_coefficient": 0.3, "rebound_coefficient": 0.8},
    "tropical_grassland": {"hardness": 1.0, "wear_coefficient": 0.25, "rebound_coefficient": 0.85}
}

material_factors = {
    "granite": {"hardness": 1.5, "wear_coefficient": 0.1, "rebound_coefficient": 0.9}  # 使用花岗岩作为材料
}

# 生成模拟数据
np.random.seed(42)

time_steps = 1000
time = np.linspace(0, 1000, time_steps)

# 使用墨西哥的气候、地貌和材料类型
climate_type = "tropical_grassland"  # 假设是热带草原气候
landform_type = "tropical_desert"  # 假设是热带沙漠地貌
material_type = "granite"  # 假设使用花岗岩材料

# 获取影响因子
climate = climate_factors[climate_type]
landform = landform_factors[landform_type]
material = material_factors[material_type]

# 初始条件
hardness_base = 200.0
wear_coefficient_base = 0.25
rebound_coefficient_base = 0.6

# 模拟环境影响
hardness = hardness_base + climate["hardness"] + landform["hardness"] + material["hardness"]
wear_coefficient = wear_coefficient_base + climate["wear_coefficient"] + landform["wear_coefficient"] + material["wear_coefficient"]
rebound_coefficient = rebound_coefficient_base + climate["rebound_coefficient"] + landform["rebound_coefficient"] + material["rebound_coefficient"]

# 线性变化的硬度
hardness_over_time = hardness + 0.1 * time  # 仅修改硬度为线性变化

# 继续保持磨损系数和反弹系数的三角函数形式
wear_coefficient_over_time = wear_coefficient + 0.05 * np.cos(time / 100)
rebound_coefficient_over_time = rebound_coefficient + 0.03 * np.sin(time / 50)

# 创建三维坐标轴
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 绘制三维曲面
ax.plot_trisurf(hardness_over_time, wear_coefficient_over_time, rebound_coefficient_over_time, cmap='viridis', edgecolor='none')

# 添加标题和标签
ax.set_title('3D Visualization of Hardness, Wear Coefficient, and Rebound Coefficient for Mexico (Granite Material)', fontsize=18)
ax.set_xlabel('Hardness', fontsize=14)
ax.set_ylabel('Wear Coefficient', fontsize=14)
ax.set_zlabel('Rebound Coefficient', fontsize=14)

# 添加色条
fig.colorbar(ax.plot_trisurf(hardness_over_time, wear_coefficient_over_time, rebound_coefficient_over_time, cmap='viridis', edgecolor='none'))

# 展示图形
plt.show()
