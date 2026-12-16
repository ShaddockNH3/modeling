# 2024 华数杯 C 题：基于最短路径法讨论旅游路径规划问题

## 获奖

省级三等奖（C 题）

## 简介

面向外国游客境内短期旅游规划，建立城市-景点路径规划模型，比较 Dijkstra、贪心、遗传算法与蚁群算法在大规模路网上的求解效果。

## 目录结构

- `paper/huashu-cup-2024-paper.pdf`：论文终稿（67 页）
- `code/`：7 个算法脚本（路线图可视化、Dijkstra、贪心、遗传、蚁群）
- `data/README.md`：数据占位说明

## 环境要求

Python 3.10+，依赖见 `requirements.txt`（numpy / matplotlib / networkx）

## 快速开始

### 1. 安装依赖

```bash
cd 02-huashu-cup-2024
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### 2. 数据准备

当前脚本内置了示例城市与简化景点数据（便于演示算法）；完整复现需将官方 C 题城市景点 CSV 整理为脚本内的城市/评分/通行时间结构（下一阶段会补数据加载脚本）。

### 3. 运行步骤

```bash
cd 02-huashu-cup-2024
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python 山的路线图.py               # 路线/网络可视化
python 第三问，Dijkstra算法.py      # 最短路径基准
python 第三问，贪心算法.py
python 第三问，遗传算法.py          # 启发式求解
python 第四问，遗传算法.py
python 第五问，蚁群算法.py
python 第五问，遗传算法.py
```
预期产物：各脚本输出求解路径与对比指标（部分脚本保存图片）；论文中的路径方案对应 07 号脚本运行结果。

## 复现备注

- 本仓库脚本保留原始相对路径与中文文件名，若移动脚本位置需同步调整读取路径。
- 当前复现状态：**整理中，待逐脚本实测验证**；报告结果来自论文原件，实测输出将在下一轮更新到本 README。
- 许可：代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
