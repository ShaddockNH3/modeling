# Modeling

个人数学建模竞赛与项目档案：历年赛题的**论文、求解代码、结果图表与复现说明**。

- 作者：shaddocknh3
- 仓库：<https://github.com/ShaddockNH3/modeling>（私有，整理完成后公开）
- 许可：代码 [MIT](./LICENSE)；论文、图表、文档与演示文稿 CC BY-NC-SA 4.0

## 项目总览

| 编号 | 目录 | 竞赛 / 主题 | 获奖情况 | 复现状态 |
| --- | --- | --- | --- | --- |
| 01 | [`01-electrical-cup-2024`](./01-electrical-cup-2024) | 2024 电工杯 B 题 | 国家级三等奖（不设省奖） | ✅ 已实测通过（5/5 脚本） |
| 02 | [`02-huashu-cup-2024`](./02-huashu-cup-2024) | 2024 华数杯 C 题 | 省级三等奖 | 待整理（脚本为示例数据版） |
| 03 | [`03-cumcm-2024`](./03-cumcm-2024) | 2024 全国大学生数学建模竞赛 B 题 | 省级一等奖 | ✅ 已实测通过（16/16 脚本） |
| 04 | [`04-mcm-icm-2025`](./04-mcm-icm-2025) | 2025 MCM/ICM A 题 | F 奖（Finalist） | 待补点云数据与验证 |
| 05 | [`05-statistical-modeling-2025`](./05-statistical-modeling-2025) | 2025 统计建模 | 未提交 | 待整理（脚本为演示数据版） |
| 06 | [`06-electrical-cup-2025`](./06-electrical-cup-2025) | 2025 电工杯 A 题 | 国家级二等奖 | 待补数据与验证 |
| 07 | [`07-cumcm-2025`](./07-cumcm-2025) | 2025 全国大学生数学建模竞赛 A 题 | 省级一等奖 | 待整理入口与验证 |
| 08 | [`08-talks`](./08-talks) | 经验分享 | — | 不涉及运行 |

每个专题目录结构统一：

```text
<project>/
├── README.md          # 赛题、方法、目录说明、部署与运行步骤
├── requirements.txt   # Python 依赖清单
├── paper/             # 论文终稿（仅 PDF）
├── code/              # 求解与分析脚本
├── figures/           # 论文图表与结果可视化
├── results/           # 主要结果表格（如有）
└── data/README.md     # 数据占位说明（原始附件不随仓库分发）
```

## 快速开始（通用流程）

```bash
# 1. 克隆
git clone https://github.com/ShaddockNH3/modeling.git
cd modeling/<project>

# 2. 创建环境（建议 Python 3.10 ~ 3.11；TensorFlow/Open3D 对 3.13 支持有限）
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt

# 3. 准备数据：按该目录 data/README.md 的说明从官方渠道下载附件
#    放到 README 中写明的路径（多数脚本默认读取当前目录下的数据文件）

# 4. 运行：见各专题 README 的“运行步骤”
```

> 数据、随机种子与字体说明：部分脚本输出图表依赖中文字体（如 `SimHei`、`Arial Unicode MS`），Linux 环境请安装 Noto Sans CJK 并在脚本顶部替换字体名；涉及随机过程的脚本请固定 `random.seed` / `np.random.seed` 后再比较结果。

## 可复现性现状与路线

目标：**克隆 + 按 README 装环境 + 获取数据 + 一条命令跑出结果**。目标正在逐步达成：

- ✅ **已验证**：
  - `01-electrical-cup-2024`：Python 3.12.3 + 锁定依赖（见 `requirements.lock.txt`），5 个脚本全部 exit 0；修复了第二、三问线性规划约束写反导致的 infeasible/unbounded 问题（详见该目录 README）。
  - `03-cumcm-2024`：Python 3.12.3 + 锁定依赖，16 个脚本全部 exit 0，输出论文中的抽样样本量、决策树成本、贝叶斯 m/n 成本、p 区间与回归平面方程。
- ⏳ **待验证**：02、04、05、06、07。主要缺口为数据未入库或脚本仍为草稿/演示版本（如 02 使用脚本内示例城市数据、05 使用模拟序列、07 的 `code/main.py` 为占位），后续逐项补齐并实测。
- 📦 **数据获取**：能公开的小体积数据放在 GitHub Release（标签 `data-v1`）：<https://github.com/ShaddockNH3/modeling/releases/tag/data-v1>。私有仓库阶段可用：
  ```bash
  gh release download data-v1 -R ShaddockNH3/modeling -p "01-electrical-cup-2024-data.zip"
  ```
  暂未发布的专题仍按各目录 `data/README.md` 从官方渠道获取。
- 🔒 依赖：已验证专题提供 `requirements.lock.txt`（实测通过的环境版本）；其余先给出 `requirements.txt`，跑通后补 lock。

## 关于数据与第三方材料

以下内容**未纳入仓库**：各竞赛官方赛题/附件（版权归主办方）、第三方论文/年鉴/报告/工具书、美赛点云原始文件（`.e57` / `.ply`，约 767 MB）、含个人信息的报名表格与承诺书。论文中引用的数据与文献版权归原作者所有，已在参考文献中标注。

## 许可协议

- **代码**（`code/` 下 `.py` / `.m` / `.cpp` 等）：[MIT License](./LICENSE)
- **论文、图表、文档与演示文稿**：CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享）

## 声明

本仓库内容为个人学习与竞赛记录，仅供学习交流，不构成任何商业服务或结论保证。若发现疏漏或版权问题，请通过 Issue 联系处理。
