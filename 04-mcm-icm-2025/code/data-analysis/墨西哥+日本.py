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

# 修改硬度系数为三角函数（模拟周期性环境波动）
hardness_over_time = hardness + 0.05 * np.sin(time / 100)  # 硬度有微弱波动

# 修改磨损系数为线性变化（随着时间的推移逐渐增加）
wear_coefficient_over_time = wear_coefficient + 0.0002 * time  # 线性增加，模拟逐渐磨损

# 继续保持反弹系数的三角函数形式（模拟周期性波动）
rebound_coefficient_over_time = rebound_coefficient + 0.02 * np.sin(time / 50)

# 第二组数据
climate_factors_2 = {
    "temperate_monsoon": {"hardness": 1.35, "wear_coefficient": 0.23, "rebound_coefficient": 0.86},
    "subtropical_monsoon": {"hardness": 1.2, "wear_coefficient": 0.18, "rebound_coefficient": 0.95},
    "mediterranean": {"hardness": 1.3, "wear_coefficient": 0.17, "rebound_coefficient": 0.92}
}

landform_factors_2 = {
    "highland_mountain": {"hardness": 1.5, "wear_coefficient": 0.2, "rebound_coefficient": 0.8}
}

material_factors_2 = {
    "wood": {"hardness": 0.6, "wear_coefficient": 0.3, "rebound_coefficient": 0.7}  # 木材作为材料
}

# 生成第二组模拟数据
climate_type_2 = "temperate_monsoon"  # 假设是温带季风气候
landform_type_2 = "highland_mountain"  # 高山地貌
material_type_2 = "wood"  # 木材材料

# 获取影响因子
climate_2 = climate_factors_2[climate_type_2]
landform_2 = landform_factors_2[landform_type_2]
material_2 = material_factors_2[material_type_2]

# 初始条件
hardness_base_2 = 200.0
wear_coefficient_base_2 = 0.25
rebound_coefficient_base_2 = 0.6

# 模拟环境影响
hardness_2 = hardness_base_2 + climate_2["hardness"] + landform_2["hardness"] + material_2["hardness"]
wear_coefficient_2 = wear_coefficient_base_2 + climate_2["wear_coefficient"] + landform_2["wear_coefficient"] + material_2["wear_coefficient"]
rebound_coefficient_2 = rebound_coefficient_base_2 + climate_2["rebound_coefficient"] + landform_2["rebound_coefficient"] + material_2["rebound_coefficient"]

# 修改硬度系数为三角函数（模拟周期性环境波动）
hardness_over_time_2 = hardness_2 + 0.05 * np.sin(time / 100)  # 硬度有微弱波动

# 修改磨损系数为线性变化（随着时间的推移逐渐增加）
wear_coefficient_over_time_2 = wear_coefficient_2 + 0.0002 * time  # 线性增加，模拟逐渐磨损

# 继续保持反弹系数的三角函数形式（模拟周期性波动）
rebound_coefficient_over_time_2 = rebound_coefficient_2 + 0.02 * np.sin(time / 50)

# 创建三维坐标轴
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 绘制第一组数据（使用冷色）
surf1 = ax.plot_trisurf(hardness_over_time, wear_coefficient_over_time, rebound_coefficient_over_time, cmap='cool', edgecolor='none')

# 绘制第二组数据（使用暖色）
surf2 = ax.plot_trisurf(hardness_over_time_2, wear_coefficient_over_time_2, rebound_coefficient_over_time_2, cmap='hot', edgecolor='none')

# 添加标题和标签
ax.set_title('Granite vs Wood', fontsize=18)
ax.set_xlabel('Hardness', fontsize=12)
ax.set_ylabel('Wear Coefficient', fontsize=12)
ax.set_zlabel('Rebound Coefficient', fontsize=12)

# 去除网格
ax.grid(False)

# 展示图形
plt.show()
