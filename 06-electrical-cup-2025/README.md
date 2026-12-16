# 2025 电工杯 A 题：光伏电站发电功率日前预测问题

## 论文

- `paper/electrical-cup-2025-paper.pdf`

## 方法与实现

- 气象数据归一化与特征工程
- 线性回归、SVR、RNN/LSTM、Transformer、IDW、XGBoost 等多模型预测
- 误差分析与对比
- 代码：`code/problem1` ~ `problem4`，误差分析在 `code/error-analysis/`

## 目录

- `paper/electrical-cup-2025-paper.pdf`：论文终稿
- `code/`：按问题分目录的预测与误差分析脚本
  - `problem1/school`：校内站点数据处理
  - `problem1/stanford`：斯坦福公开数据分析
- `data/`：数据占位

## 依赖



## 数据说明

numpy、pandas、matplotlib、scikit-learn、tensorflow/keras、xgboost、joblib（见脚本 import）原始赛题与附件未随仓库分发，说明见 `data/README.md`。
