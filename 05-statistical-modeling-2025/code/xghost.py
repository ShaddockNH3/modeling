import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score

# 创建输出目录（修复文件保存错误）
output_dir = 'xgboost_results'
os.makedirs(output_dir, exist_ok=True)

# 设置中文显示（确保系统已安装SimHei字体）
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False

# 模拟数据（2015-2023年）
years = np.arange(2015, 2024)
gdp = np.array([11.2, 12.1, 13.0, 13.9, 14.8, 15.7, 16.6, 17.5, 18.4])
edu = np.array([8.1, 8.3, 8.6, 8.9, 9.2, 9.5, 9.7, 10.0, 10.2])
marriage = np.array([9.9, 9.6, 9.2, 8.7, 8.3, 7.9, 7.2, 6.6, 5.8])

# 2024年待预测数据
gdp_2024 = 19.3
edu_2024 = 10.5

# 创建时序数据集
data = pd.DataFrame({
    'GDP': np.concatenate([gdp, [gdp_2024]]),
    '教育水平': np.concatenate([edu, [edu_2024]]),
    '结婚率': np.concatenate([marriage, [np.nan]])
}, index=np.arange(2015, 2025))

# 添加时序特征
data['时间趋势'] = data.index - data.index.min()

# 划分数据集
train = data.loc[2015:2023].copy()  # 修复SettingWithCopyWarning
test = data.loc[2024:2024].copy()

# 定义特征列
features = ['GDP', '教育水平', '时间趋势']

# 转换数据格式
dtrain = xgb.DMatrix(train[features], label=train['结婚率'])
dtest = xgb.DMatrix(test[features])

# 模型参数（修正参数名）
params = {
    'objective': 'reg:squarederror',
    'learning_rate': 0.05,       # 降低学习率防止过拟合
    'max_depth': 2,             # 减少树深度
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'alpha': 0.1,               # 添加L1正则化
    'lambda': 0.1,              # 添加L2正则化
    'eval_metric': 'rmse'
}

# 训练模型（使用正确参数名）
model = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=200,        # 替代n_estimators参数
    evals=[(dtrain, 'train')],
    early_stopping_rounds=20,
    verbose_eval=False
)

# 生成预测结果
train_pred = model.predict(dtrain)
test['预测结婚率'] = model.predict(dtest)

# 评估指标
rmse = np.sqrt(mean_squared_error(train['结婚率'], train_pred))
r2 = r2_score(train['结婚率'], train_pred)
print(f"训练集评估：RMSE={rmse:.3f}‰，R²={r2:.3f}")

# 可视化配置
plt.figure(figsize=(12, 6))

# 趋势对比图
plt.subplot(1,2,1)
plt.plot(train.index, train['结婚率'], 'o-', label='实际值')
plt.plot(train.index, train_pred, 's--', label='拟合值')
plt.plot(test.index, test['预测结婚率'], 'r*', markersize=15, label='2024预测')
plt.title('结婚率预测趋势分析', pad=15)
plt.xlabel('年份', labelpad=10)
plt.ylabel('结婚率（‰）', labelpad=10)
plt.grid(alpha=0.3)
plt.legend()

# 特征重要性
plt.subplot(1,2,2)
xgb.plot_importance(model, height=0.6, importance_type='weight')
plt.title('变量重要性排序', pad=15)
plt.xlabel('F-Score', labelpad=10)
plt.grid(alpha=0.3)

# 保存结果
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '结果可视化.png'), dpi=300, bbox_inches='tight')
pd.concat([train, test]).to_excel(os.path.join(output_dir, '预测数据表.xlsx'))

print(f"\n2024年预测结婚率：{test['预测结婚率'].values[0]:.2f}‰")
print(f"结果已保存至 {os.path.abspath(output_dir)} 目录")