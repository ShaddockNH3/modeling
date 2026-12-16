import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from semopy import Model
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# 设置中文字体（解决中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统使用
# plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # MacOS系统使用
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 1. 模拟数据 (替换为实际数据)
years = np.arange(2015, 2024)
gdp = np.array([11.2, 12.1, 13.0, 13.9, 14.8, 15.7, 16.6, 17.5, 18.4])  # 单位：万亿元
edu = np.array([8.1, 8.3, 8.6, 8.9, 9.2, 9.5, 9.7, 10.0, 10.2])       # 平均受教育年限
marriage = np.array([9.9, 9.6, 9.2, 8.7, 8.3, 7.9, 7.2, 6.6, 5.8])    # 结婚率‰ (2015-2023)

# 2. 数据标准化（分离特征与目标）
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X = pd.DataFrame({'GDP':gdp, 'Education':edu})
y = marriage.reshape(-1, 1)

# 标准化特征和目标
X_std = scaler_X.fit_transform(X)
y_std = scaler_y.fit_transform(y).flatten()

# 创建标准化数据框
data_std = pd.DataFrame(X_std, columns=X.columns, index=years)
data_std['Marriage'] = y_std

# 3. SEM模型构建与拟合
model_spec = '''
# 结构方程
Marriage ~ GDP + Education
GDP ~~ Education  # 控制经济与教育相关性
'''

model = Model(model_spec)
model.fit(data_std)
estimates = model.inspect(std_est=True)
print("标准化参数估计:\n", estimates)

# 4. 提取路径系数（修复KeyError问题）
beta_gdp = estimates[(estimates['lval'] == 'Marriage') & 
                     (estimates['op'] == '~') & 
                     (estimates['rval'] == 'GDP')]['Estimate'].values[0]

beta_edu = estimates[(estimates['lval'] == 'Marriage') & 
                     (estimates['op'] == '~') & 
                     (estimates['rval'] == 'Education')]['Estimate'].values[0]

# 5. 2024年预测
new_data = pd.DataFrame({'GDP':[19.3], 'Education':[10.5]}, index=[2024])
new_data_std = scaler_X.transform(new_data)  # 仅标准化特征

# 预测标准化结婚率（假设无截距项）
marriage_pred_std = beta_gdp * new_data_std[0][0] + beta_edu * new_data_std[0][1]

# 反标准化预测值
marriage_pred = scaler_y.inverse_transform([[marriage_pred_std]])[0][0]

# 6. 残差分析与可视化（修复赋值错误）
# 正确提取预测值（确保获取Series格式）
predictions = model.predict(data_std)
if isinstance(predictions, pd.DataFrame):
    data_std['Predicted'] = predictions['Marriage'].values  # 明确提取指定列
else:
    data_std['Predicted'] = predictions
data_std['Residuals'] = data_std['Marriage'] - data_std['Predicted']

plt.figure(figsize=(14, 6))

# 图1：实际值、拟合值与预测值趋势
plt.subplot(1, 2, 1)
# 反标准化实际值
actual_original = scaler_y.inverse_transform(data_std[['Marriage']])
# 反标准化预测值
predicted_original = scaler_y.inverse_transform(data_std[['Predicted']])

plt.plot(years, actual_original, 'o-', label='实际结婚率')
plt.plot(years, predicted_original, 's--', label='模型拟合值')
plt.plot(2024, marriage_pred, 'r*', markersize=12, label='2024预测值')
plt.title('结婚率趋势：实际值 vs 预测值')
plt.xlabel('年份')
plt.ylabel('结婚率（‰）')
plt.legend()
plt.grid(alpha=0.3)

# 图2：标准化残差诊断
plt.subplot(1, 2, 2)
sns.histplot(data_std['Residuals'], kde=True, color='#2ca02c')
plt.axvline(0, color='red', linestyle='--', alpha=0.8)
plt.title('标准化残差分布')
plt.xlabel('标准化残差')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\n2024年预测结婚率：{marriage_pred:.2f}‰")