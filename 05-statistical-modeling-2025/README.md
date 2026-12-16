# 2025 统计建模：“鹊桥”算法——基于多数据融合与机器学习的婚恋观建模及结婚率动态预测

## 获奖

未提交

## 简介

构建“鹊桥”算法框架：PCA + LDA 提取婚姻意愿/单身倾向指数，SEM 分析经济、教育与性别意识对婚育决策的影响路径，XGBoost 对结婚率进行动态预测。

## 目录结构

- `paper/statistical-modeling-2025-paper.pdf`：论文（10 页，由原 docx 经 HTML 中转导出）
- `code/`：`sem.py`（SEM 路径分析）、`xghost.py`（XGBoost 预测）、`test.py`（残差/趋势示例）
- `figures/`：论文图表与可视化
- `results/forecast-table.xlsx`：预测数据表
- `data/README.md`：数据占位说明

## 环境要求

Python 3.10+，依赖见 `requirements.txt`（numpy / pandas / matplotlib / scikit-learn / seaborn / xgboost / semopy）

## 快速开始

### 1. 安装依赖

```bash
cd 05-statistical-modeling-2025
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### 2. 数据准备

注意：当前 `code/` 中 3 个脚本使用的是**内置模拟序列**（用于展示建模流程与出图），并非论文最终使用的原始统计数据；完整复现论文图表需补入论文数据集（下一阶段整理）。

### 3. 运行步骤

```bash
cd 05-statistical-modeling-2025
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python sem.py      # SEM 路径模型与图
python xghost.py   # XGBoost 预测（输出到 xgboost_results/）
python test.py     # 残差/趋势示例
```
预期产物：SEM 路径图、残差/预测图及 `xgboost_results/` 输出（对应仓库 `figures/` 与 `results/`）。

## 复现备注

- 本仓库脚本保留原始相对路径与中文文件名，若移动脚本位置需同步调整读取路径。
- 当前复现状态：**整理中，待逐脚本实测验证**；报告结果来自论文原件，实测输出将在下一轮更新到本 README。
- 许可：代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
