# 2025 电工杯 A 题：光伏电站发电功率日前预测问题

## 获奖

国家级二等奖（A 题）

## 简介

对光伏电站发电功率进行日前预测：气象数据归一化与特征工程，分别使用线性回归、SVR、RNN/LSTM、Transformer、IDW 空间插值、XGBoost 等方法，并进行误差与稳定性分析。

## 目录结构

- `paper/electrical-cup-2025-paper.pdf`：论文终稿（118 页）
- `code/problem1/school`、`code/problem1/stanford`：问题 1 数据处理与预测
- `code/problem2`：线性回归 / SVR / RNN
- `code/problem3`：LSTM / Transformer
- `code/problem4`：IDW / LR / XGBoost / LSTM 融合
- `code/error-analysis/`：误差指标汇总与对比绘图
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明

## 环境要求

- Python 3.10~3.12（TensorFlow 兼容性；实测环境为 3.12）
- `numpy`、`pandas`、`matplotlib`、`scikit-learn`、`xgboost`、`joblib`、`tensorflow`、`openpyxl`
- 深度学习模型训练建议 GPU 或 Colab

## 数据准备

需官方附件及气象/功率原始数据（`problem*_all.xlsx`、`weather_data.xlsx`、`2017_pv_raw.csv`、`daily_9am_data.csv` 等，总计约 170 MB+），原始数据未随仓库分发，按 `data/README.md` 从电工杯官方渠道获取；脚本默认读取各自目录下的同名数据文件。

## 代码整理状态（2026-12-16）

已完成：

- 清除 AI 生成残留的拟人化注释与输出（「小猫娘/主人/喵/喵呜」等）、emoji 和口语化提示；
- 删除「此处省略函数定义，请从上一版复制」等无效占位注释（实际函数均存在）；
- 修复未定义变量：`problem3/2_lstm.py` 补充 `OUTPUT_TRAIN_SHEET_NAME` / `OUTPUT_TEST_SHEET_NAME` 常量；`problem4/4_LR.py` 补充 `import traceback`；
- 修复可移植性：把 `problem3`、`problem4` 中写死的 Colab 路径 `/content/drive/MyDrive/elect_cup_2025/` 改为脚本所在目录（`os.path.dirname(os.path.abspath(__file__)) + os.sep`）；
- 删除重复/临时脚本：`error-analysis/1_errer_copy.py`、`problem1/stanford/test.py`；
- 全部 23 个脚本通过 `py_compile` 与 `pyflakes` 静态检查（无 undefined name / syntax error）。

**尚未完成**：端到端实测。原因：脚本依赖 TensorFlow（本机实测环境尚未安装）和 170 MB+ 原始 Excel/CSV 数据，且 LSTM/Transformer 训练耗时较长；下一步将把数据打包到 Release 并在独立虚拟环境中逐脚本实测、回填本表。

## 运行顺序（对应原工作流）

```bash
cd 06-electrical-cup-2025
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.lock.txt
# 按 data/README.md 准备数据并放入对应 code/ 子目录
cd code/problem1/stanford
python 1_to_my_data.py && python 2_add_date.py && python problem1.py
cd ../problem2
python 1_guiyi.py && python 2_xianxing.py && python 3_svr.py && python 4_rnn.py
cd ../problem3
python 1_weather_guiyi.py && python 2_lstm.py && python 3_transformer.py
cd ../problem4
python 1_weather_guiyi.py && python 2_IDW.py && python 3_lstm_IDW.py && python 4_LR.py && python 6_XG.py
cd ../error-analysis
python all_error.py
```

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
