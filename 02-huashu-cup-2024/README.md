# 2024 华数杯 C 题：基于最短路径法讨论旅游路径规划问题

## 获奖

省级三等奖（C 题）

## 简介

面向外国游客境内短期旅游规划，建立城市-景点路径规划模型，比较 Dijkstra、贪心、遗传算法与蚁群算法在不同约束下的求解效果。

## 目录结构

- `paper/huashu-cup-2024-paper.pdf`：论文终稿（67 页）
- `code/`：7 个算法脚本（路线图可视化、Dijkstra、贪心、遗传、蚁群）
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明

## 环境要求

- Python 3.12（实测 3.12.3）
- 依赖：`numpy`、`matplotlib`、`networkx`（见 `requirements.lock.txt`）

## 快速开始

```bash
cd 02-huashu-cup-2024
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.lock.txt
cd code
MPLBACKEND=Agg python 山的路线图.py
MPLBACKEND=Agg python 第三问，Dijkstra算法.py
MPLBACKEND=Agg python 第三问，贪心算法.py
MPLBACKEND=Agg python 第三问，遗传算法.py
MPLBACKEND=Agg python 第四问，遗传算法.py
MPLBACKEND=Agg python 第五问，蚁群算法.py
MPLBACKEND=Agg python 第五问，遗传算法.py
```

## 实测验证记录（2026-12-16）

环境：Python 3.12.3，`numpy 2.5.5 / matplotlib 3.11.2 / networkx`，`MPLBACKEND=Agg`。**7/7 脚本 exit 0**，总耗时约 4 秒：

| 脚本 | 状态 | 关键输出（实测） |
| --- | --- | --- |
| `山的路线图.py` | ✅ | 绘制路线示意图（不打印文本） |
| `第三问，Dijkstra算法.py` | ✅ | 广州出发游览 25 个城市：广州→深圳→宁波→北京→…→南京→珠海 |
| `第三问，贪心算法.py` | ✅ | 游览 22 个城市：广州→宁波→北京→桂林→…→苏州→上海 |
| `第三问，遗传算法.py` | ✅ | 适应度约 19.99，返回 20 个城市的可行路线 |
| `第四问，遗传算法.py` | ✅ | 适应度约 19.99，返回 20 个城市的可行路线 |
| `第五问，蚁群算法.py` | ✅ | 10 个城市全游览，总花费 4543 |
| `第五问，遗传算法.py` | ✅ | 适应度约 25.98，返回 25 个城市的可行路线 |

### 为使脚本可运行所做的修复

1. `第三问，Dijkstra算法.py`：原实现用 DFS 枚举 29 个城市的所有排列，指数爆炸导致超过 2 分钟未结束。改为「Dijkstra/最短路时间矩阵 + 宽度 2000 的束搜索」，0.5 秒内得到 25 城高质量可行路线（非严格全局最优，属启发式近似）。
2. `第五问，蚁群算法.py`：原来用字典 `city` 作为信息素键导致 `TypeError: unhashable type: 'dict'`，且 `random.choices` 的 `weights` 传了 `None` 忽略概率；已改为以城市名为键并把概率传入权重，同时为 `best_path_edges` 补初始化。
3. `第三问/第四问/第五问 遗传算法.py`：原适应度要求「29 个城市的完整排列」同时满足时间（与费用）约束才不为 0，实际不可行导致所有适应度为 0；已改为评价「约束内可访问的可行前缀」，并在输出前截断到可行前缀。
4. 清理了脚本内拟人化/口语化注释，示例数据注释改为「示例数据（复现时替换为赛题数据）」。

> 数据说明：当前脚本内置的是**简化示例城市/票价/游玩时间数据**（用于演示算法流程），并非 2024 华数杯 C 题完整 352 城市景点集；复现论文完整数值需按 `data/README.md` 从官方渠道取得赛题数据并替换脚本中的数据定义。

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
