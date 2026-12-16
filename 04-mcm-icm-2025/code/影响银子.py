import numpy as np
import matplotlib.pyplot as plt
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
    "fjord": {"hardness": 1.5, "wear_coefficient": 0.22, "rebound_coefficient": 0.9},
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

# 线性变化的硬度
hardness_over_time = hardness + 0.1 * time  # 仅修改硬度为线性变化

# 继续保持磨损系数和反弹系数的三角函数形式
wear_coefficient_over_time = wear_coefficient + 0.05 * np.cos(time / 100)
rebound_coefficient_over_time = rebound_coefficient + 0.03 * np.sin(time / 50)

# 平滑化数据
def smooth_data(data, window_size=5):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

smooth_hardness = smooth_data(hardness_over_time)
smooth_wear_coefficient = smooth_data(wear_coefficient_over_time)
smooth_rebound_coefficient = smooth_data(rebound_coefficient_over_time)

# 生成前10个时间步长的数据
result_data = []
for i in range(10):
    result_data.append({
        'time': i,
        'hardness': smooth_hardness[i] if i < len(smooth_hardness) else smooth_hardness[-1],
        'wear_coefficient': smooth_wear_coefficient[i] if i < len(smooth_wear_coefficient) else smooth_wear_coefficient[-1],
        'rebound_coefficient': smooth_rebound_coefficient[i] if i < len(smooth_rebound_coefficient) else smooth_rebound_coefficient[-1]
    })

# 将结果转换为 DataFrame 方便展示
df = pd.DataFrame(result_data)

# 绘制硬度随时间变化的图形
plt.figure(figsize=(10, 6))
plt.plot(time[:len(smooth_hardness)], smooth_hardness, label="Hardness")
plt.title("Hardness Over Time (Linear Change)")
plt.xlabel("Time")
plt.ylabel("Hardness")
plt.grid(True)
plt.show()

# 绘制磨损系数随时间变化的图形
plt.figure(figsize=(10, 6))
plt.plot(time[:len(smooth_wear_coefficient)], smooth_wear_coefficient, label="Wear Coefficient", color="orange")
plt.title("Wear Coefficient Over Time")
plt.xlabel("Time")
plt.ylabel("Wear Coefficient")
plt.grid(True)
plt.show()

# 绘制反弹系数随时间变化的图形
plt.figure(figsize=(10, 6))
plt.plot(time[:len(smooth_rebound_coefficient)], smooth_rebound_coefficient, label="Rebound Coefficient", color="green")
plt.title("Rebound Coefficient Over Time")
plt.xlabel("Time")
plt.ylabel("Rebound Coefficient")
plt.grid(True)
plt.show()
