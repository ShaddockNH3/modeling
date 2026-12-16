# 2025 电工杯 A 题：光伏电站发电功率日前预测问题

## 获奖

国家级二等奖（A 题）

## 简介

对光伏电站发电功率进行日前预测：气象数据归一化与特征工程，分别使用线性回归、SVR、RNN/LSTM、Transformer、IDW 空间插值、XGBoost 等模型，并进行误差与稳定性分析。

## 目录结构

- `paper/electrical-cup-2025-paper.pdf`：论文终稿（118 页）
- `code/problem1/school`、`code/problem1/stanford`：问题 1 数据处理与理论功率计算
- `code/problem2`：线性回归 / SVR / RNN
- `code/problem3`：LSTM / Transformer
- `code/problem4`：IDW / LR / XGBoost / LSTM 融合
- `code/error-analysis/`：误差指标汇总与对比绘图
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明

## 环境要求

- Python 3.12（实测 3.12.3；TensorFlow 2.22.0）
- `numpy`、`pandas`、`matplotlib`、`scikit-learn`、`xgboost`、`joblib`、`tensorflow`、`openpyxl`（见 `requirements.lock.txt`）
- macOS 上 XGBoost 需要 `libomp`（本次通过 LLVM 自带 `libomp.dylib` 提供 `DYLD_LIBRARY_PATH`）；深度学习脚本默认在 CPU 上训练较慢，建议 GPU/Colab

## 数据获取

数据包已发布在 GitHub Release（标签 `data-v1`，约 23 MB）：

```bash
cd 06-electrical-cup-2025
gh release download data-v1 -R ShaddockNH3/modeling -p "06-electrical-cup-2025-data.zip"
unzip ../06-electrical-cup-2025-data.zip -d code/
```

压缩包会补齐 `problem1/stanford`、`problem1/school`、`problem2`、`problem3`、`problem4`（含 9 个站点天气数据）与 `error-analysis/results.xlsx`（含 `all`/`day` 工作表）；详见 `data/README.md`。

## 快速开始

```bash
cd 06-electrical-cup-2025
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.lock.txt
gh release download data-v1 -R ShaddockNH3/modeling -p "06-electrical-cup-2025-data.zip"
unzip ../06-electrical-cup-2025-data.zip -d code/
cd code
export MPLBACKEND=Agg
```

按原工作流顺序运行（各脚本在自身目录读写数据）：

```bash
# 问题1：斯坦福公开数据与校内数据
cd problem1/stanford
python 1_to_my_data.py && python 2_add_date.py && python problem1.py
cd ../school
python 3_to_short_9.py && python 4_to_short_14.py

# 问题2：清洗归一化 → 线性回归 / SVR / RNN
cd ../../problem2
python 1_guiyi.py && python 2_xianxing.py && python 3_svr.py && python 4_rnn.py

# 问题3：气象归一化 → LSTM / Transformer
cd ../problem3
python 1_weather_guiyi.py && python 2_lstm.py && python 3_transformer.py

# 问题4：天气融合（IDW / LR / XGBoost）与 LSTM 融合
cd ../problem4
python 1_weather_guiyi.py && python 2_IDW.py && python 4_LR.py && python 6_XG.py
python 3_lstm_IDW.py && python 5_lstm_LR.py && python 7_lstm_XG.py

# 误差分析
cd ../error-analysis
python all_error.py
python 1_errer.py && python 2_ep_by_time_no.py && python 3_ep_by_time_no.py
```

## 实测验证记录（2026-12-16）

环境：macOS，Python 3.12.3，TensorFlow 2.22.0，依赖见 `requirements.lock.txt`，`MPLBACKEND=Agg`。**23 个脚本全部通过验证**（其中 5 个深度学习脚本在临时副本以 `EPOCHS=1` 冒烟验证管线，完整训练轮数未全部重跑）：

| 脚本 | 状态 | 关键输出/说明 |
| --- | --- | --- |
| `problem1/stanford/1_to_my_data.py` | ✅ | 读取 `2017_pv_raw.csv` 生成 `2017_pv_15min.csv` |
| `problem1/stanford/2_add_date.py` | ✅ | 为 `testproblem1.xlsx` 补齐时间列 |
| `problem1/stanford/problem1.py` | ✅ | 读取 `testproblem1.csv` 计算并保存 `testproblem1_with_calculations.csv` |
| `problem1/school/3_to_short_9.py`、`4_to_short_14.py` | ✅ | 生成 `daily_9am_data.csv`、`daily_2pm_data.csv`（缺少 `1_normalization_train.csv` 时自动回退读取 `testproblem1.csv`） |
| `problem2/1_guiyi.py`、`2_xianxing.py`、`3_svr.py` | ✅ | 生成 `problem2_processed.xlsx`、`problem2_forecast_results.xlsx`、`problem2_SVR_forecast_results.xlsx` |
| `problem2/4_rnn.py` | ✅（106 s，默认 20 epochs 全量完成） | 训练 RNN 并生成 `problem2_RNN_forecast_results.xlsx` |
| `problem3/1_weather_guiyi.py` | ✅ | 生成 `normalized_multi_sheet_data.xlsx` |
| `problem3/2_lstm.py` | ✅（冒烟 EPOCHS=1，90 s） | 训练/预测/保存 `problem3_LSTM_NWP_val_sheet_forecast_results_v5.xlsx`；默认 30 epochs 未完整重跑 |
| `problem3/3_transformer.py` | ✅（冒烟 EPOCHS=1，81 s） | 保存 `problem3_Transformer_NWP_forecast_results_v1.xlsx`；默认 50 epochs 未完整重跑 |
| `problem4/1_weather_guiyi.py`、`2_IDW.py`、`4_LR.py`、`6_XG.py` | ✅ | 生成各归一化/融合天气结果 `weather_XG.xlsx` 等（XGBoost 需 libomp） |
| `problem4/3_lstm_IDW.py`、`5_lstm_LR.py`、`7_lstm_XG.py` | ✅（冒烟 EPOCHS=1，各约 85~90 s） | 均成功保存 `problem3_LSTM_NWP_val_sheet_forecast_results_v5_final.xlsx`；默认 30 epochs 未完整重跑 |
| `error-analysis/all_error.py`、`1_errer.py`、`2_ep_by_time_no.py`、`3_ep_by_time_no.py` | ✅ | 输出 `error_all_results.xlsx`、误差指标汇总、瞬时误差散点图与 `prediction_weekly_comparison_grid.png` |

### 清理与修复内容

- 清除 AI 生成残留的拟人化注释/输出（「小猫娘/主人/喵/喵呜/魔法」等）、emoji 与口语化提示；
- 删除「此处省略函数定义，请从上一版复制」等无效占位注释（函数实际存在）；
- 修复未定义变量：`problem3/2_lstm.py` 补 `OUTPUT_TRAIN_SHEET_NAME`/`OUTPUT_TEST_SHEET_NAME`；`problem4/4_LR.py` 补 `import traceback`；
- 修复可移植性：`problem3`/`problem4` 中写死的 Colab 路径 `/content/drive/MyDrive/elect_cup_2025/` 改为脚本所在目录；`problem1/school` 脚本支持 `date` 列并兼容回退 `testproblem1.csv`；
- 删除重复/临时脚本 `error-analysis/1_errer_copy.py`、`problem1/stanford/test.py`；删除 `problem1/stanford/problem1.py` 中未使用的 `helloworld()`；
- 修复 `error-analysis/3_ep_by_time_no.py` 在非单调/含空值日期索引上 `.loc` 切片报错（改为布尔区间切片并丢弃 NaT）。

> 说明：完整 30/50 epochs 训练需要较长时间（CPU 上每个 LSTM 脚本约 8~10 分钟以上），本次验证保留了 `EPOCHS` 原值，仅在临时副本中改为 1 轮确认数据-训练-预测-保存全链路通过；原始论文使用的训练轮数见脚本顶部常量。

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
