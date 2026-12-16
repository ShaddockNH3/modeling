import numpy as np
import pandas as pd
from pandas import read_csv
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# 假设你知道的常量时间t，可以直接指定
constant_time = 1200  # 你可以根据实际情况修改这个时间值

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

# 假设你有6个数据集 (q2_1.csv 到 q2_6.csv)
data_files = ["q2_1.csv", "q2_2.csv", "q2_3.csv", "q2_4.csv", "q2_5.csv", "q2_6.csv"]

# 假设你知道的常量时间t，可以直接指定
constant_time = 1200  # 你可以根据实际情况修改这个时间值

# 获取影响因子
climate_type = "tropical_rainforest"  # 可以根据需求替换不同气候类型
landform_type = "karst"  # 可以根据需求替换不同地貌类型
material_type = "granite"  # 可以根据需求替换不同材料类型

climate = climate_factors[climate_type]
landform = landform_factors[landform_type]
material = material_factors[material_type]

# 模拟环境影响
hardness_base = 200.0
wear_coefficient_base = 0.25
rebound_coefficient_base = 0.6

hardness = hardness_base + climate["hardness"] + landform["hardness"] + material["hardness"]
wear_coefficient = wear_coefficient_base + climate["wear_coefficient"] + landform["wear_coefficient"] + material["wear_coefficient"]
rebound_coefficient = rebound_coefficient_base + climate["rebound_coefficient"] + landform["rebound_coefficient"] + material["rebound_coefficient"]

# 环境函数
H_func = lambda t: hardness + 20 * np.sin(0.05 * t)  # 硬度函数（以时间t为自变量）
K_func = lambda t: 5e-6 * (1 + 0.03 * t) + wear_coefficient  # 磨损系数函数（以时间t为自变量）
R_func = lambda t: rebound_coefficient + 5 * np.cos(0.1 * t)  # 弹性函数（以时间t为自变量）

# 加载所有数据集
datasets = [read_csv(file) for file in data_files]

# 训练集（前5个数据集）和验证集（第6个数据集）
train_data = pd.concat(datasets[:5], ignore_index=True)
test_data = datasets[5]  # 第6个数据集用于验证

# 为训练集和验证集计算环境函数值
train_data['H'] = H_func(constant_time)
train_data['K'] = K_func(constant_time)
train_data['R'] = R_func(constant_time)

test_data['H'] = H_func(constant_time)
test_data['K'] = K_func(constant_time)
test_data['R'] = R_func(constant_time)

# 选择特征（X）和目标变量（y）
features = ['x', 'y', 'z', 'hmax_z', 'nx', 'ny', 'nz', 'F', 'L', 'grad_x', 'grad_y', 'grad_z', 'curl_x', 'curl_y', 'curl_z', 'div', 'H', 'K', 'R']

# 训练集
X_train = train_data[features]
y_train = train_data['wear']

# 测试集
X_test = test_data[features]
y_test = test_data['wear']

# 处理无穷大或过大的数值
X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
X_train.fillna(X_train.mean(), inplace=True)

X_test.replace([np.inf, -np.inf], np.nan, inplace=True)
X_test.fillna(X_test.mean(), inplace=True)

# 标准化数据
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 创建并训练线性回归模型
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# 对测试集进行预测
y_pred = model.predict(X_test_scaled)

# 计算R²值（决定系数）
r2_score = model.score(X_test_scaled, y_test)
print(f"R²值: {r2_score}")

# 计算均方误差（MSE）
mse = mean_squared_error(y_test, y_pred)
print(f"均方误差 (MSE): {mse}")

# 计算残差
residuals = y_test - y_pred

# 可视化残差图
plt.figure(figsize=(10, 6))

# 绘制残差（误差）
plt.scatter(y_test, residuals, color='green', label='$R^2$')

# 添加一条零线，表示实际值与预测值相等的情况
plt.axhline(0, color='black', linestyle='--')

# 添加标签和标题
plt.xlabel('x')
plt.ylabel('y')

# 显示图例
plt.legend()

# 显示图形
plt.show()

# 输出残差信息
print("残差值（前10个）：", residuals[:10])


