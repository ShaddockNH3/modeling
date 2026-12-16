import numpy as np
import matplotlib.pyplot as plt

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

# 生成模拟数据
np.random.seed(42)

time_steps = 1000
time = np.linspace(0, 1000, time_steps)

# 使用Matplotlib默认样式
plt.style.use('ggplot')

# 创建图形
plt.figure(figsize=(14, 10))

# 迭代所有气候类型进行绘制
for climate_type, climate in climate_factors.items():
    rebound_coefficient = climate["rebound_coefficient"]

    # 为每种气候类型生成一个随机的偏移量和噪声
    random_offset = np.random.uniform(-0.1, 0.1)  # 随机偏移量
    noise = np.random.normal(0, 0.02, size=time_steps)  # 正态分布噪声

    # 生成回弹系数随时间变化的曲线，加上偏移量和噪声
    rebound_coefficient_over_time = rebound_coefficient + 0.03 * np.sin(time / 50) + random_offset + noise
    # 绘制该气候类型的回弹系数曲线，设置不同的颜色和线型
    plt.plot(time, rebound_coefficient_over_time, label=f'{climate_type}', linewidth=2)

# 添加标题和标签
plt.title('Rebound Coefficient Over Time for Different Climate Types with Bias and Noise', fontsize=20, fontweight='bold')
plt.xlabel('Time (Years)', fontsize=16)
plt.ylabel('Rebound Coefficient', fontsize=16)

# 添加图例，调整位置为右侧且遮挡曲线
plt.legend(loc='center left', bbox_to_anchor=(0.75, 0.5), fontsize=12, title="Climate Types", title_fontsize='13', shadow=True, framealpha=0.8)

# 设置X轴和Y轴的范围
plt.xlim(0, 1000)
plt.ylim(min([climate["rebound_coefficient"] for climate in climate_factors.values()]) - 0.2,
         max([climate["rebound_coefficient"] for climate in climate_factors.values()]) + 0.2)

# 展示图形
plt.show()
