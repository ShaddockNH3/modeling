# 2025 统计建模：“鹊桥”算法——婚恋观建模及结婚率动态预测

## 论文

- `paper/statistical-modeling-2025-paper.pdf`

## 方法与实现

- PCA + LDA 提取婚姻意愿/单身倾向指数
- 结构方程模型（SEM）分析影响路径
- XGBoost 对结婚率动态预测
- 代码：`code/sem.py`、`code/xghost.py`、`code/test.py`
- 图表：`figures/`；结果：`results/forecast-table.xlsx`

## 目录

- `paper/statistical-modeling-2025-paper.pdf`：论文（由原 docx 经 HTML 中转导出）
- `code/`：SEM 与 XGBoost 脚本
- `figures/`：可视化图
- `results/`：预测数据表
- `data/`：数据占位

## 依赖



## 数据说明

numpy、pandas、matplotlib、semopy（或同等 SEM 库）、xgboost、scikit-learn（见脚本 import）原始赛题与附件未随仓库分发，说明见 `data/README.md`。
