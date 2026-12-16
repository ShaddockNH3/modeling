# 2025 电工杯 A 题：光伏电站发电功率日前预测问题

## 获奖

国家级二等奖（A 题）

## 简介

对光伏电站发电功率进行日前预测：气象数据归一化与特征工程，分别使用线性回归、SVR、RNN/LSTM、Transformer、IDW 空间插值、XGBoost 等模型，并做误差与稳定性分析。

## 目录结构

- `paper/electrical-cup-2025-paper.pdf`：论文终稿（118 页）
- `code/problem1/school`、`code/problem1/stanford`：问题1 数据处理与预测
- `code/problem2`：线性回归 / SVR / RNN
- `code/problem3`：LSTM / Transformer
- `code/problem4`：IDW / LR / XGBoost 及 LSTM 融合
- `code/error-analysis/`：误差指标与对比分析
- `data/README.md`：数据占位说明

## 环境要求

Python 3.10~3.11（TensorFlow 兼容性），依赖见 `requirements.txt`（numpy / pandas / matplotlib / scikit-learn / xgboost / joblib / tensorflow / openpyxl）；训练深度学习模型建议使用 GPU 或 Colab。

## 快速开始

### 1. 安装依赖

```bash
cd 06-electrical-cup-2025
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### 2. 数据准备

需官方附件及太阳能/气象原始数据（脚本中涉及的 `2017_pv_raw.csv`、`daily_9am_data.csv`、`*_weather_data.xlsx`、`*_all.xlsx` 等）；原始数据约 170 MB+，未入库。

### 3. 运行步骤

```bash
cd 06-electrical-cup-2025
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 按 data/README.md 准备原始数据，放入 code/problem*/ 对应目录
cd code/problem1/stanford
python 1_to_my_data.py && python 2_add_date.py && python problem1.py
cd ../../problem2
python 1_guiyi.py && python 2_xianxing.py && python 3_svr.py && python 4_rnn.py
cd ../problem3
python 1_weather_guiyi.py && python 2_lstm.py && python 3_transformer.py
cd ../problem4
python 1_weather_guiyi.py && python 2_IDW.py && python 3_lstm_IDW.py && python 6_XG.py
cd ../error-analysis
python all_error.py
```
预期产物：各问题预测结果 xlsx（如 `problem2_*_forecast_results.xlsx`、`problem3_LSTM_*` 等）与误差指标汇总 `error_all_results.xlsx`；对应论文图表。

## 复现备注

- 本仓库脚本保留原始相对路径与中文文件名，若移动脚本位置需同步调整读取路径。
- 当前复现状态：**整理中，待逐脚本实测验证**；报告结果来自论文原件，实测输出将在下一轮更新到本 README。
- 许可：代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
