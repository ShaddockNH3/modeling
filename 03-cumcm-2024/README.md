# 2024 全国大学生数学建模竞赛：对生产过程中的决策问题的优化分析

## 简介

针对企业零部件/成品检验与多工序生产决策，使用二项分布抽样检验、决策树、蒙特卡洛模拟、贝叶斯分析与多工序优化，给出最小化成本方案。

## 目录结构

- `paper/cumcm-2024-paper.pdf`：论文终稿（57 页）
- `code/problem1` ~ `problem4`：按问题拆分的求解脚本（共 16 个）
- `figures/problem1` ~ `problem4`：论文结果图（PNG）
- `results/supporting-material.xlsx`：支撑材料汇总
- `data/README.md`：数据占位说明

## 环境要求

Python 3.10+，依赖见 `requirements.txt`（numpy / pandas / matplotlib / scikit-learn / scipy / joblib）

## 快速开始

### 1. 安装依赖

```bash
cd 03-cumcm-2024
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### 2. 数据准备

本专题核心代码以参数仿真与解析计算为主，不依赖 E 题 468 MB 原始 CSV；如需核对题面数据可从国赛官方渠道获取。

### 3. 运行步骤

```bash
cd 03-cumcm-2024
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python problem1/1.问题1的求解.py        # 问题1 抽样检测方案
python problem2/2问题2的求解.py          # 问题2 决策树/生产决策
python problem3/3.问题3的mn求解.py       # 问题3 多工序贝叶斯优化
python problem4/4.问题4下问题2求解.py    # 问题4 扩展分析
```
预期产物：各问题结果数值与 `figures/` 中的对应图表（拒绝/接受关系图、六种情况决策树、贝叶斯分析图、三维拟合/残差图）。

## 复现备注

- 本仓库脚本保留原始相对路径与中文文件名，若移动脚本位置需同步调整读取路径。
- 当前复现状态：**整理中，待逐脚本实测验证**；报告结果来自论文原件，实测输出将在下一轮更新到本 README。
- 许可：代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
