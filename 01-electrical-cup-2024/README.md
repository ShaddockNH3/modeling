# 2024 电工杯 B 题：大学生平衡膳食食谱的优化设计及评价

## 简介

针对大学生膳食营养问题，构建营养评价与食谱优化模型，使用线性规划/多目标优化设计满足营养约束且成本合理的食谱。

## 目录结构

- `paper/electrical-cup-2024-paper.pdf`：论文终稿（39 页）
- `code/`：5 个求解脚本（男/女生评分、男女最优评分、第二问、第三问）
- `results/`：优化食谱与营养成分评价表（xlsx）
- `data/README.md`：数据占位说明

## 环境要求

Python 3.10+，依赖见 `requirements.txt`（numpy / pandas / scipy / openpyxl）

## 快速开始

### 1. 安装依赖

```bash
cd 01-electrical-cup-2024
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### 2. 数据准备

需从电工杯官方渠道获取附件 1~3（男/女生一日食谱、食堂三餐统计）以及食物成分表。脚本默认从**当前工作目录**读取 `ALL.xlsx`、`食堂数据.xlsx`、`附件*.xlsx`。

### 3. 运行步骤

```bash
cd 01-electrical-cup-2024
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 将官方附件与整理后的 ALL.xlsx、食堂数据.xlsx 放入 code/（文件名与脚本一致）
cd code
python 男生评分.py      # 输出男生氨基酸/营养评分
python 女生评分.py      # 输出女生评分
python 男女最优评分.py  # 输出最优食谱评分结果
python 第二问.py
python 第三问.py
```
预期产物：控制台评分输出及对应 Excel 结果；论文中的食谱表对应 `results/` 下表格。

## 复现备注

- 本仓库脚本保留原始相对路径与中文文件名，若移动脚本位置需同步调整读取路径。
- 当前复现状态：**整理中，待逐脚本实测验证**；报告结果来自论文原件，实测输出将在下一轮更新到本 README。
- 许可：代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
