# 2025 全国大学生数学建模竞赛：无人机烟幕干扰弹的投放策略问题

## 论文

- `paper/cumcm-2025-paper.pdf`

## 方法与实现

- 几何建模与遮蔽时间计算
- 遗传算法、局部搜索、多智能体协同优化
- 多目标评价与稳定性/误差分析
- 代码入口：`code/`（总控 `main.py`、`q3-q4.py`、`q5.py` 等）
- 子目录：`code/Q1` ~ `code/Q5_2` 按问题拆分；`code/uav-optimizer/` 为独立优化的飞行器模块；`code/supplementary-analysis-1/2` 为补充分析

## 目录

- `paper/cumcm-2025-paper.pdf`：论文终稿
- `code/`：求解代码与说明 md
- `figures/`：论文图与稳定性/误差分析图
- `results/`：提交结果表
- `data/`：数据占位

## 依赖



## 数据说明

numpy、pandas、matplotlib、scipy；详见 `code/requirements.txt` 与 `code/uav-optimizer/requirements.txt`原始赛题与附件未随仓库分发，说明见 `data/README.md`。
