# 2025 全国大学生数学建模竞赛 A 题：无人机烟幕干扰弹的投放策略问题

## 获奖

省级一等奖（A 题）

## 简介

针对无人机烟幕干扰弹投放策略：问题 1 建立几何遮蔽模型并计算单机单弹有效遮蔽时长；问题 2 使用暴力搜索与遗传算法优化单机多约束投放参数；问题 3 考虑多机多弹协同的时序编码遗传算法与 Nelder-Mead 局部搜索；问题 4 三机协同质心模型优化与稳定性/误差分析；问题 5 多智能体分层架构（HERA）与质心模型综合评估。全流程自包含参数化计算，不依赖外部原始附件。

## 目录结构

- `paper/cumcm-2025-paper.pdf`：论文终稿（39 页）
- `code/`：29 个 Python 脚本 + 4 个说明文档
  - `code/Q1/`：问题 1 遮蔽模型（`problem1.py`、`problem1_final_model.py`、`p2.py`）
  - `code/Q2/`：问题 2 暴力搜索、遗传算法、逆向设计、ML 对比（`problem2_brute_force.py`、`problem2_ga.py`、`problem2_inverse_design.py`、`problem2_ml_ab_test.py`、`q2.md`）
  - `code/Q3/`：问题 3 时序编码 GA、Nelder-Mead、报告生成（`problem3_final_report.py`、`problem3_ga.py`、`problem3_ga_nelder.py`、`problem3_ga_timing.py`、`r1.py`）
  - `code/Q4/`：问题 4 质心模型、验证、贡献度/岛屿调参（`problem4_final_validation.py`、`problem4_ga.py`、`problem4_ga_contribution_tuning.py`、`problem4_ga_island_tuning.py`、`q4.md`）
  - `code/Q5_1/`：问题 5 质心/多目标评估（`problem5_final_centroid_system.py`、`optimizers_cloud.py`）
  - `code/Q5_2/`：HERA 多智能体协同（`main.py`、`config.py`、`hera_components.py`、`physics_engine.py`、`utils.py`、`README_FINAL.md`）
  - `code/supplementary-analysis-1/`、`code/supplementary-analysis-2/`：效能热力图/导弹热力图脚本
  - `code/` 根目录：绘图与汇总脚本（`q3-q4.py`、`q3_q4_tu.py`、`q5.py`、`shenmi.py`）
- `figures/`：论文图、稳定性/误差分析图、热力图
- `results/`：`result1.xlsx`、`result3.xlsx`、`result3000.xlsx`、`shenmi_result3.xlsx`
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明

## 环境要求

- Python 3.12（实测 3.12.3）
- `numpy`、`pandas`、`matplotlib`、`scipy`、`scikit-learn`、`plotly`、`kaleido`、`openpyxl`（见 `requirements.lock.txt`）

## 快速开始

```bash
cd 07-cumcm-2025
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.lock.txt
cd code
export MPLBACKEND=Agg
```

常用入口（按论文问题顺序）：

```bash
python Q1/problem1_final_model.py        # 问题1 动态轮廓+双重遮蔽标准
python Q2/problem2_ga.py                 # 问题2 遗传算法优化（质心代理 + 动态轮廓校验）
python Q2/problem2_brute_force.py        # 问题2 网格暴力搜索（约 37s）
python Q2/problem2_inverse_design.py     # 问题2 逆向设计
python Q2/problem2_ml_ab_test.py         # 问题2 ML 代理模型对比（约 20s）
python Q3/problem3_final_report.py       # 问题3 结果报告
python Q3/problem3_ga_timing.py          # 问题3 相对时序编码 GA（约 23s）
python Q3/problem3_ga_nelder.py          # 问题3 GA + Nelder-Mead（约 80s）
python Q3/r1.py                          # 生成 result1.xlsx
python Q4/problem4_final_validation.py   # 问题4 三机协同验证
python Q4/problem4_ga.py                 # 问题4 三机质心模型优化
python Q5_1/problem5_final_centroid_system.py   # 问题5 质心三层架构（种群 200×500 代，耗时较长）
python Q5_2/main.py                      # HERA 多智能体调度（约 48s，输出 result3.xlsx）
python q3-q4.py && python q3_q4_tu.py && python q5.py   # 稳定性/误差/性能对比图
python shenmi.py                         # 生成 30.02s 部署方案 result3.xlsx
cd supplementary-analysis-1 && python haha.py   # 效能热力图（自动读取同级或 ../../results/shenmi_result3.xlsx）
cd ../supplementary-analysis-2 && python shenmi.py  # 导弹三维热力图（需要 kaleido）
```

## 实测验证记录（2026-12-16）

环境：Python 3.12.3，依赖见 `requirements.lock.txt`，`MPLBACKEND=Agg`。**29 个脚本中 28 个实测 exit 0**，代表结果：

| 脚本组 | 状态 | 关键输出（实测） |
| --- | --- | --- |
| `Q1/problem1_final_model.py` | ✅ | 部分遮蔽总时长 1.4820 s；完全遮蔽总时长 1.3920 s |
| `Q2/problem2_ga.py` | ✅ | 质心代理 4.72 s；动态轮廓部分遮蔽 4.80 s、完全遮蔽 4.53 s |
| `Q2/problem2_brute_force.py` | ✅（36.7s） | 最优遮蔽时长 3.2100 s（9000 次评估） |
| `Q2/problem2_inverse_design.py` | ✅ | 反解策略：角度 178.15°、速度 132.62 m/s、投放 0.06 s、引信 3.80 s |
| `Q2/problem2_ml_ab_test.py` | ✅（19.7s） | ML 策略真实遮蔽时长 4.42 s |
| `Q3/problem3_final_report.py` | ✅ | 报告输出遮蔽时长 7.54 s 等策略表 |
| `Q3/problem3_ga.py` / `problem3_ga_timing.py` / `problem3_ga_nelder.py` | ✅ | 输出三弹时序最优策略（如 179.46°、138.33 m/s、3 枚弹投放与引信时刻） |
| `Q4/problem4_final_validation.py` / `problem4_ga.py` / 两个 tuning | ✅（2~92s） | 输出三机协同策略与遮蔽时长（验证脚本输出 11.04 s） |
| `Q5_2/main.py` | ✅（47.5s） | HERA 规划输出最优评分并保存 `result3.xlsx` |
| `Q5_1/problem5_final_centroid_system.py` | ✅（缩减参数冒烟） | 默认种群 200、迭代 500 代运行超过 13 分钟未完成（建议后台运行）；临时副本改 `pop_size=12, generations=3` 后全流程 exit 0 并输出完整策略报告，证明代码链路可运行 |
| `shenmi.py` / `supplementary-analysis-1/haha.py` / `supplementary-analysis-2/shenmi.py` | ✅ | 分别生成 `result3.xlsx`、`effectiveness_heatmap.png`、`missile_heatmap_white.png` |
| `q3-q4.py` / `q3_q4_tu.py` / `q5.py` / `Q1/*` / `Q3/r1.py` 等 | ✅ | 正常生成对应图片/结果表 |

### 清理与修复内容

- 删除占位/无效文件：`code/main.py`（仅 `Hello, World!`）、`code/test.py`（环境自测）、空的 `code/README.md` 与 `code/requirements.txt`、`code/uav-optimizer/`（除 `physics.py` 外均为 1 行占位注释的残缺模块）、`Q5_1/multi_target_evaluation_centroid.py`（导入不存在的 `problem5_cloud_centroid_optimized`）。
- 清理注释与输出：删除拟人化/emoji/口语化注释（「小猫娘/主人/喵/魔法/作战指令」等）及「此处省略函数代码，请从上一版复制」的残留占位注释；保留真实算法说明。
- 修复 `Q5_2/main.py` 保存 Excel 时调用 `openpyxl Worksheet.write_string` 导致的 `AttributeError`，改为用 DataFrame 写入 Summary 表。
- 修复 `supplementary-analysis-1/haha.py` 对 `result3.xlsx` 的路径依赖（支持读取 `../../results/shenmi_result3.xlsx`）。
- 说明：`Q5_1/problem5_final_centroid_system.py` 默认参数耗时很长，本次以缩减种群/迭代数的副本验证了输出流程；全量参数结果未在本次重跑。

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
