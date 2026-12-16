# Modeling

个人数学建模竞赛与项目档案：历年赛题的**论文、求解代码、结果图表与复现说明**。

- 作者：shaddocknh3
- 仓库：<https://github.com/ShaddockNH3/modeling>（私有，整理完成后公开）
- 许可：代码 [MIT](./LICENSE)；论文、图表、文档与演示文稿 CC BY-NC-SA 4.0

## 项目总览

| 编号 | 目录 | 竞赛 / 主题 | 获奖情况 | 复现状态 |
| --- | --- | --- | --- | --- |
| 01 | [`01-electrical-cup-2024`](./01-electrical-cup-2024) | 2024 电工杯 B 题：大学生平衡膳食食谱优化 | 国家级三等奖（不设省奖） | ✅ 实测 5/5 脚本（修复线性规划约束 bug） |
| 02 | [`02-huashu-cup-2024`](./02-huashu-cup-2024) | 2024 华数杯 C 题：旅游路径规划 | 省级三等奖 | ✅ 实测 7/7 脚本（修复 Dijkstra 超时、蚁群、GA 适应度；示例数据） |
| 03 | [`03-cumcm-2024`](./03-cumcm-2024) | 2024 全国大学生数学建模竞赛 B 题：生产决策优化 | 省级一等奖 | ✅ 实测 16/16 脚本 |
| 04 | [`04-mcm-icm-2025`](./04-mcm-icm-2025) | 2025 MCM/ICM A 题：Stairway to Wear | F 奖（Finalist） | ✅ 实测 20/20 脚本（open3d 需 libusb；小体积点云已放 Release） |
| 05 | [`05-statistical-modeling-2025`](./05-statistical-modeling-2025) | 2025 统计建模：“鹊桥”算法 | 未提交 | ✅ 实测 3/3 脚本（脚本内为模拟数据，非论文原始统计数据） |
| 06 | [`06-electrical-cup-2025`](./06-electrical-cup-2025) | 2025 电工杯 A 题：光伏功率日前预测 | 国家级二等奖 | ✅ 验证 23/23 脚本（5 个 LSTM/Transformer 以 EPOCHS=1 冒烟；数据见 Release） |
| 07 | [`07-cumcm-2025`](./07-cumcm-2025) | 2025 全国大学生数学建模竞赛 A 题：无人机烟幕干扰弹投放策略 | 省级一等奖 | ✅ 实测 28/29 脚本；1 个长时优化脚本以缩减参数冒烟通过（全量 >13 分钟） |
| 08 | [`08-talks`](./08-talks) | 经验分享：数学建模美赛经验分享 | — | 不涉及运行 |

每个专题目录结构统一：

```text
<project>/
├── README.md          # 赛题、方法、目录说明、部署与运行步骤、实测记录
├── requirements.txt   # Python 依赖清单（已验证专题附 requirements.lock.txt）
├── paper/             # 论文终稿（仅 PDF）
├── code/              # 求解与分析脚本（已清理占位/拟人注释与无效文件）
├── figures/           # 论文图表与结果可视化
├── results/           # 主要结果表格（如有）
└── data/README.md     # 数据占位说明（原始附件不随仓库分发）
```

## 快速开始（通用流程）

```bash
# 1. 克隆
git clone https://github.com/ShaddockNH3/modeling.git
cd modeling/<project>

# 2. 创建环境（建议 Python 3.12；TensorFlow/Open3D 对 3.13 支持有限）
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt     # 已验证专题可装 requirements.lock.txt

# 3. 获取数据：按该目录 README / data/README.md 从 Release 或官方渠道获取

# 4. 运行：见各专题 README 的“快速开始/运行步骤”
```

> 部分脚本依赖中文字体（`SimHei`、`Arial Unicode MS`），Linux 环境请安装 Noto Sans CJK 并替换脚本顶部字体设置；随机模拟类脚本（如 03）未固定种子时重跑会有小幅数值波动。

## 复现与代码清理

- **已验证**：01、02、03、04、05、06、07 全部专题均已清理并实测（06 的 5 个深度学习脚本及 07 的 Q5_1 长时脚本采用缩减训练轮数/种群迭代做管线冒烟，默认全量参数耗时较长未完整重跑）；详见各目录 README 的「实测验证记录」。
- **代码清理（2026-12-16）**：清理全部专题中的 AI 生成残留（拟人化注释/输出、emoji、口语化提示、「此处省略函数、请复制上一版」占位注释）；删除空文件、Hello World 占位入口、重复副本与残缺占位模块（如 07 的 `uav-optimizer/`）；04 的脚本改为英文可读文件名；修复多处运行期 bug（详见各专题 README）。
- **数据 Release**：<https://github.com/ShaddockNH3/modeling/releases/tag/data-v1>
  - `01-electrical-cup-2024-data.zip`：`ALL.xlsx`、`食堂数据.xlsx`
  - `04-mcm-icm-2025-derived-data.zip`：美赛派生 CSV + 小体积点云（q1/q2/data1~6、1.ply~6.ply、converted_file.ply）
  - `06-electrical-cup-2025-data.zip`：2025 电工杯复现输入数据与中间表（约 23 MB）
  - 其余专题数据将按需继续补充
- **数据边界**：官方赛题/附件、第三方论文/年鉴/书籍、767 MB 原始点云、含个人信息的报名表格均未入库。

## 许可协议

- **代码**（`code/` 下 `.py` / `.m` / `.cpp` 等）：[MIT License](./LICENSE)
- **论文、图表、文档与演示文稿**：CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享）

## 声明

本仓库内容为个人学习与竞赛记录，仅供学习交流，不构成任何商业服务或结论保证。若发现疏漏或版权问题，请通过 Issue 联系处理。
