# 2025 MCM/ICM A 题：Stairway to Wear（台阶磨损与行为分析）

## 获奖

F 奖 / Finalist（A 题）

## 简介

基于台阶点云数据（e57/ply），完成点云预处理、坐标变换、梯度/散度/旋度特征场分析，比较墨西哥与日本台阶磨损模式，并结合卷积网络建模。

## 目录结构

- `paper/mcm-icm-2025-paper.pdf`：论文终稿（25 页）
- `code/`：主流程脚本；`code/data-analysis/`：点云读取、清洗、特征分析脚本
- `figures/`：结果可视化（梯度、散度、旋度、对比图、k-means 等）
- `data/README.md`：数据占位说明（点云约 767 MB，未入库）

## 环境要求

Python 3.10~3.11（open3d 对 3.13 支持有限），依赖见 `requirements.txt`（numpy / pandas / matplotlib / scikit-learn / scipy / seaborn / open3d）

## 快速开始

### 1. 安装依赖

```bash
cd 04-mcm-icm-2025
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### 2. 数据准备

需准备官方点云数据（`.e57` / `.ply`）与中间 CSV；脚本默认读取 `data/` 下 `converted_file.ply`、`data.csv`、`q1.csv`、`q2_*.csv` 等文件（与原始脚本工作目录对应）。大型点云建议从官方渠道或后续发布的 Release 附件获取。

### 3. 运行步骤

```bash
cd 04-mcm-icm-2025
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 将点云与中间数据放入 code 对应目录（参考 data/README.md 与脚本内文件名）
cd code/data-analysis
python 0.open3d.py          # 点云读取与格式转换（e57 → ply/csv）
python 12.墨西哥.py         # 墨西哥台阶处理
python 13.日本.py           # 日本台阶处理
python 10.环境材料以及地貌.py
cd ..
python 一大堆东西.py        # 主分析/特征场计算
python 第四问，线性回归.py
```
预期产物：`figures/` 下的特征场图（梯度/散度/旋度）、墨西哥-日本对比图与第四问回归/偏差图。

## 复现备注

- 本仓库脚本保留原始相对路径与中文文件名，若移动脚本位置需同步调整读取路径。
- 当前复现状态：**整理中，待逐脚本实测验证**；报告结果来自论文原件，实测输出将在下一轮更新到本 README。
- 许可：代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
