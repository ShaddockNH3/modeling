# 2024 全国大学生数学建模竞赛 B 题：对生产过程中的决策问题的优化分析

## 获奖

省级一等奖（B 题）

## 简介

针对企业生产过程中的抽样检验与多工序决策问题：问题 1 用二项分布设计抽样检测方案；问题 2 用决策树 + 蒙特卡洛模拟求解六种情况下的最优检测/拆解决策与最小成本；问题 3 用贝叶斯分析求解多工序（m 道工序、n 个零配件）的平均成本；问题 4 扩展讨论 p 区间与三维拟合关系。

## 目录结构

- `paper/cumcm-2024-paper.pdf`：论文终稿（57 页）
- `code/problem1` ~ `problem4`：16 个求解/可视化脚本
- `figures/problem1` ~ `problem4`：论文结果图（PNG）
- `results/supporting-material.xlsx`：支撑材料汇总
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明（E 题 468 MB CSV 等未入库，本专题脚本不依赖）

## 环境要求

- Python 3.12（实测 3.12.3）
- 依赖：`numpy`、`pandas`、`matplotlib`、`scikit-learn`、`scipy`、`joblib`、`openpyxl`

## 快速开始

```bash
cd 03-cumcm-2024
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.lock.txt      # 实测通过环境
# 或：pip install -r requirements.txt

cd code
# 问题 1：抽样检测方案与可视化
python problem1/1.问题1的求解.py
python problem1/1.问题1拒绝情况可视化.py
python problem1/1.问题1接受情况可视化.py
python problem1/标准二项分布图.py

# 问题 2：六种情况决策树与最小成本（会在当前目录生成 decision_tree_case_*.png）
python problem2/2问题2的求解.py

# 问题 3：贝叶斯分析与 m/n 求解（mn 求解需从标准输入输入 m、n，例如 3、30）
python problem3/3.贝叶斯分析图.py
printf "3\n30\n" | python problem3/3.问题3的mn求解.py
python problem3/3问题3的28求解.py

# 问题 4：p 区间、扩展决策树与三维拟合/可视化
python problem4/4.问题4p区间的确定.py
python problem4/4.问题4下问题2求解.py
python problem4/4.问题4下问题3的28求解.py
python problem4/4.问题4下问题3的mn求解.py
python problem4/问题四p的正态分布.py
python problem4/问题四三维散点图.py
python problem4/问题四三维残差分析.py
python problem4/问题四三维线性拟合.py
```

> 无图形界面环境请加 `MPLBACKEND=Agg`。部分脚本使用随机模拟但未固定随机种子，重复运行数值会有小幅波动；需要严格复现时可在脚本开头加 `np.random.seed(...)` / `random.seed(...)`。

## 实测验证记录（2026-12-16）

环境：macOS，Python 3.12.3，`numpy 2.5.5 / pandas 3.1.2 / scikit-learn 1.10.0 / scipy 1.18.1`，`MPLBACKEND=Agg`。**16/16 脚本 exit 0**，总耗时约 65 秒，代表输出：

| 脚本 | 状态 | 关键输出（实测） |
| --- | --- | --- |
| `problem1/1.问题1的求解.py` | ✅ | 拒收/接收比例曲线；满足接收条件的样本量 `[22, 37, 38, 51, 52, 53, 64, 65, 66, 67]`，平均值 51.5 |
| `problem2/2问题2的求解.py` | ✅ | 六种情况最优决策与最小成本，如情况 1 为 9.15、情况 2 为 11.30、情况 6 为 8.14；生成 6 张决策树 PNG |
| `problem3/3.问题3的mn求解.py` | ✅（stdin 输入 3,30） | 3 道工序、30 个零配件平均总成本 **95.07** |
| `problem3/3问题3的28求解.py` | ✅ | 输出 2 道/8 个零配件相关的并行模拟结果 |
| `problem4/4.问题4p区间的确定.py` | ✅ | 输出 `0.06269088936839551`（即 p 的临界值，对应 1-upper_bound） |
| `problem4/4.问题4下问题2求解.py` | ✅ | 扩展六种情况最小成本（如情况1 9.11、情况6 8.14） |
| `problem4/4.问题4下问题3的28求解.py` | ✅ | 输出 m×n 组合下的平均成本表（m=1~10） |
| `problem4/问题四三维线性拟合.py` | ✅ | 回归平面方程 `w = 12.1271 * m + 1.5870 * n + 13.8672` |

其余可视化脚本（拒绝/接受情况、贝叶斯图、p 正态分布、三维散点/残差）均正常退出；它们使用 `plt.show()`，无头环境不会落盘，论文用图保存在 `figures/`。

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
