import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

# 定义影响因子的字典
climate_factors = {
    "tropical_rainforest": {"hardness": 1.1, "wear_coefficient": 0.2, "rebound_coefficient": 0.9},
    "tropical_grassland": {"hardness": 1.0, "wear_coefficient": 0.25, "rebound_coefficient": 0.85},
    "tropical_desert": {"hardness": 0.9, "wear_coefficient": 0.3, "rebound_coefficient": 0.8},
    "tropical_monsoon": {"hardness": 1.05, "wear_coefficient": 0.22, "rebound_coefficient": 0.87},
    "subtropical_monsoon": {"hardness": 1.2, "wear_coefficient": 0.18, "rebound_coefficient": 0.95},
    "mediterranean": {"hardness": 1.3, "wear_coefficient": 0.17, "rebound_coefficient": 0.92},
    "temperate_oceanic": {"hardness": 1.4, "wear_coefficient": 0.2, "rebound_coefficient": 0.85},
    "temperate_monsoon": {"hardness": 1.35, "wear_coefficient": 0.23, "rebound_coefficient": 0.86},
    "temperate_continental": {"hardness": 1.45, "wear_coefficient": 0.18, "rebound_coefficient": 0.83},
    "subarctic": {"hardness": 1.5, "wear_coefficient": 0.15, "rebound_coefficient": 0.8},
    "polar_tundra": {"hardness": 1.6, "wear_coefficient": 0.1, "rebound_coefficient": 0.75},
    "polar_icecap": {"hardness": 1.7, "wear_coefficient": 0.08, "rebound_coefficient": 0.7},
    "highland_mountain": {"hardness": 1.5, "wear_coefficient": 0.2, "rebound_coefficient": 0.8}
}

landform_factors = {
    "danxia": {"hardness": 1.2, "wear_coefficient": 0.18, "rebound_coefficient": 0.85},
    "karst": {"hardness": 1.4, "wear_coefficient": 0.2, "rebound_coefficient": 0.9},
    "coastal": {"hardness": 1.3, "wear_coefficient": 0.25, "rebound_coefficient": 0.88},
    "aeolian": {"hardness": 1.1, "wear_coefficient": 0.3, "rebound_coefficient": 0.85},
    "erosional": {"hardness": 1.2, "wear_coefficient": 0.28, "rebound_coefficient": 0.83},
    "fjord": {"hardness": 1.5, "wear_coefficient": 0.22, "rebound_coefficient": 0.9}
}

material_factors = {
    "pine": {"hardness": 0.5, "wear_coefficient": 0.4, "rebound_coefficient": 0.6},
    "oak": {"hardness": 0.8, "wear_coefficient": 0.35, "rebound_coefficient": 0.7},
    "marble": {"hardness": 1.2, "wear_coefficient": 0.2, "rebound_coefficient": 0.8},
    "granite": {"hardness": 1.5, "wear_coefficient": 0.1, "rebound_coefficient": 0.9}
}

# 生成模拟数据
np.random.seed(42)

time_steps = 1000
time = np.linspace(0, 1000, time_steps)
climate_type = "tropical_rainforest"  # 可以根据需求替换不同气候类型
landform_type = "karst"  # 可以根据需求替换不同地貌类型
material_type = "granite"  # 可以根据需求替换不同材料类型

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

# 修改硬度系数为三角函数（模拟周期性环境波动）
hardness_over_time = hardness + 0.05 * np.sin(time / 100)  # 硬度有微弱波动

# 修改磨损系数为线性变化（随着时间的推移逐渐增加）
wear_coefficient_over_time = wear_coefficient + 0.0002 * time  # 线性增加，模拟逐渐磨损

# 继续保持反弹系数的三角函数形式（模拟周期性波动）
rebound_coefficient_over_time = rebound_coefficient + 0.02 * np.sin(time / 50)

# 创建三维坐标轴
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 绘制三维曲面
ax.plot_trisurf(hardness_over_time, wear_coefficient_over_time, rebound_coefficient_over_time, cmap='viridis', edgecolor='none')

# 添加标题和标签
ax.set_title('3D Visualization of Hardness, Wear Coefficient, and Rebound Coefficient', fontsize=18)
ax.set_xlabel('Hardness', fontsize=14)
ax.set_ylabel('Wear Coefficient', fontsize=14)
ax.set_zlabel('Rebound Coefficient', fontsize=14)

# 添加色条
fig.colorbar(ax.plot_trisurf(hardness_over_time, wear_coefficient_over_time, rebound_coefficient_over_time, cmap='viridis', edgecolor='none'))

# 展示图形
plt.show()
