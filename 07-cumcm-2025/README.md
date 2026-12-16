# 2025 全国大学生数学建模竞赛：无人机烟幕干扰弹的投放策略问题

## 获奖

省级一等奖（A 题）

## 简介

针对无人机烟幕干扰弹投放策略，建立几何遮蔽模型，使用遗传算法、局部搜索与多智能体协同优化，分析不同无人机配置下的最大遮蔽时间，并做稳定性与误差分析。

## 目录结构

- `paper/cumcm-2025-paper.pdf`：论文终稿（39 页）
- `code/`：按问题拆分子目录 `Q1` ~ `Q5_2`、`supplementary-analysis-1/2` 与独立模块 `uav-optimizer/`
- `figures/`：论文图、稳定性/误差分析图
- `results/`：提交结果表 `result1.xlsx`、`result3.xlsx`、`result3000.xlsx` 等
- `data/README.md`：数据占位说明

## 环境要求

Python 3.10+，依赖见 `requirements.txt`（numpy / pandas / matplotlib / scipy / scikit-learn / plotly / openpyxl）；`code/uav-optimizer/requirements.txt` 为独立模块依赖。

## 快速开始

### 1. 安装依赖

```bash
cd 07-cumcm-2025
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### 2. 数据准备

当前各问题脚本多为参数化建模与优化计算，部分脚本读取同目录 `result*.xlsx` 模板；官方 A 题附件可从国赛官方渠道获取。

### 3. 运行步骤

```bash
cd 07-cumcm-2025
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python Q1/problem1_final_model.py   # 问题1 几何遮蔽模型
python Q2/problem2_ga.py            # 问题2 遗传算法优化
python Q3/problem3_final_report.py  # 问题3 报告级结果
python Q4/problem4_final_validation.py
python Q5_1/problem5_final_centroid_system.py
cd Q5_2 && python main.py           # HERA 多智能体协同调度
cd ../uav-optimizer && python main.py   # 独立飞行器优化模块
```
预期产物：`figures/` 中稳定性热力图、误差分析图、系统性能对比图；`results/` 中对应 `result*.xlsx`。

## 复现备注

- 本仓库脚本保留原始相对路径与中文文件名，若移动脚本位置需同步调整读取路径。
- 当前复现状态：**整理中，待逐脚本实测验证**；报告结果来自论文原件，实测输出将在下一轮更新到本 README。
- 许可：代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
