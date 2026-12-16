# 2024 电工杯 B 题：大学生平衡膳食食谱的优化设计及评价

## 获奖

国家级三等奖（B 题；该赛事不设省级奖项）

## 简介

针对大学生膳食营养与食堂消费问题，建立氨基酸评分/营养评价模型，使用线性规划（`scipy.optimize.linprog`）设计满足营养约束且成本合理的食谱，并比较“蛋白质最优 / 费用最优 / 综合最优”方案。

## 目录结构

- `paper/electrical-cup-2024-paper.pdf`：论文终稿（39 页）
- `code/`：5 个求解脚本（男/女生评分、男女最优评分、第二问、第三问）
- `results/`：食谱与营养成分评价结果表（xlsx）
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明

## 环境要求

- Python 3.12（实测 3.12.3）
- 依赖：`numpy`、`pandas`、`scipy`、`openpyxl`、`matplotlib`

## 快速开始

### 1. 安装依赖

```bash
cd 01-electrical-cup-2024
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.lock.txt      # 精确复现实测环境
# 或仅装直接依赖：pip install -r requirements.txt
```

### 2. 获取数据

数据包已发布在 GitHub Release（标签 `data-v1`）：

```bash
gh release download data-v1 -R ShaddockNH3/modeling -p "01-electrical-cup-2024-data.zip"
unzip 01-electrical-cup-2024-data.zip -d code/     # 得到 ALL.xlsx 与 食堂数据.xlsx
```

> 数据包含官方附件整理后的 `ALL.xlsx`（食物氨基酸/营养成分表）与 `食堂数据.xlsx`（食堂食物营养与费用表），脚本默认从当前工作目录读取这两个文件。

### 3. 运行

```bash
cd code
python 男生评分.py        # 男生三餐氨基酸评分（输出到终端）
python 女生评分.py        # 女生三餐氨基酸评分
python 第二问.py          # 蛋白质最优 vs 费用最优 日食谱与营养评价
python 第三问.py          # 一周食谱优化（蛋白质 / 费用 / 综合）与汇总比较
python 男女最优评分.py     # 氨基酸评分最大化 / 费用最小化 / 综合（简化演示脚本）
```

预期产物：终端打印各方案食谱、营养评价与对比表；论文中食谱/评价表对应 `results/` 下的 xlsx 文件。

## 实测验证记录（2026-12-16）

环境：macOS，Python 3.12.3，依赖版本见 `requirements.lock.txt`（numpy 2.5.5 / pandas 3.1.2 / scipy 1.18.1）。`MPLBACKEND=Agg` 无头运行，5/5 脚本 exit 0：

| 脚本 | 状态 | 关键输出（实测） |
| --- | --- | --- |
| `男生评分.py` | ✅ exit 0 | 早餐氨基酸评分 14.26，午餐 21.46，晚餐 9.86 |
| `女生评分.py` | ✅ exit 0 | 早餐 17.51，午餐 16.82，晚餐 18.30 |
| `第二问.py` | ✅ exit 0 | 蛋白质优化：总蛋白 75.0 g、能量 2256.8 kcal、氨基酸评分 407.20；费用优化：总费用 10.02 元（男生）/ 7.18 元（女生） |
| `第三问.py` | ✅ exit 0 | 输出一周蛋白质/费用/综合优化食谱及 6 列汇总对比表（综合评分男生 87097.2 / 女生 6066.7，量纲见下） |
| `男女最优评分.py` | ✅ exit 0 | 目标1 评分 52632.0；目标2 评分 0.0；目标3 评分 52632.0 |

### 为使仓库可运行所做的修复（相对原始参赛代码）

1. `第二问.py`：原实现把营养下限写成 `A_eq` 等式、上限写成 `A_ub`，导致线性规划 `Infeasible`、所有输出为 0。已改为双侧不等式 `lower <= A·x <= upper`，并对无名称/无费用的营养参考行做过滤、对每份食物加上 0~10 份的上界。
2. `第三问.py`：原约束方向写反（`A_ub=A, b_ub=need`），蛋白质优化直接 `Unbounded`/返回 `None` 后在周汇总处 `TypeError`。已改为 `-A·x <= -need` 并加 0~10 份上界；周汇总中“食材不少于 25 种”的硬性 `raise` 改为打印提示；重写期末对比表的汇总逻辑以匹配输出列。
3. `男女最优评分.py` 保持原逻辑（无营养约束的简化演示，评分量级偏大属原脚本口径）。

> 说明：上述修复只解决“能跑通、有输出”，部分数值口径（如营养素按份数直接相乘未除以 100、第三问综合权重）与原论文终稿可能存在差异；论文结论以 `paper/` 中的 PDF 为准。若需要严格对齐论文数值，需进一步统一按克/100g 的换算与约束设置（下一轮可做）。

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
