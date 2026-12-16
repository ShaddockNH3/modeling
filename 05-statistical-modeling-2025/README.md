# 2025 统计建模：“鹊桥”算法——基于多数据融合与机器学习的婚恋观建模及结婚率动态预测

## 获奖

未提交

## 简介

构建“鹊桥”算法框架：PCA + LDA 提取婚姻意愿/单身倾向指数，SEM 分析经济、教育与性别意识对婚育决策的影响路径，XGBoost 对结婚率进行动态预测。

## 目录结构

- `paper/statistical-modeling-2025-paper.pdf`：论文（10 页）
- `code/sem.py`：结构方程模型（SEM）路径分析与 2024 预测、残差图
- `code/xghost.py`：XGBoost 结婚率预测（保存图表与预测表到 `xgboost_results/`）
- `code/test.py`：时间趋势/残差分析示例（保存 `Japan_GDP_Residuals_2015-2024.png`）
- `figures/`：论文图表与可视化
- `results/forecast-table.xlsx`：预测数据表
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明

## 环境要求

- Python 3.12（实测 3.12.3）
- `numpy`、`pandas`、`matplotlib`、`scikit-learn`、`seaborn`、`xgboost`、`semopy`
- macOS 上 XGBoost 需要 `libomp`（`brew install libomp`）；本次实测通过环境中的 LLVM libomp 提供（`DYLD_LIBRARY_PATH=/opt/homebrew/Cellar/llvm/*/lib`）。

## 快速开始

```bash
cd 05-statistical-modeling-2025
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.lock.txt
cd code
MPLBACKEND=Agg python sem.py
MPLBACKEND=Agg DYLD_LIBRARY_PATH=/opt/homebrew/Cellar/llvm/23.1.3_2/lib python xghost.py
MPLBACKEND=Agg python test.py
```

预期产物：SEM 参数估计表与预测值（终端）、`xgboost_results/结果可视化.png`、`xgboost_results/预测数据表.xlsx`、`Japan_GDP_Residuals_2015-2024.png`。

## 实测验证记录（2026-12-16）

环境：Python 3.12.3，`semopy`、`xgboost 3.4.1`、`scikit-learn`、`seaborn`（见 `requirements.lock.txt`）。**3/3 脚本 exit 0**：

| 脚本 | 状态 | 关键输出（实测） |
| --- | --- | --- |
| `sem.py` | ✅ | 输出标准化路径系数（GDP、Education 对 Marriage 的路径）与残差图；2024 年预测结婚率 **5.54‰** |
| `xghost.py` | ✅ | 训练集 RMSE=0.049‰、R²=0.999；2024 年预测结婚率 **5.90‰**；输出图片与 `预测数据表.xlsx` |
| `test.py` | ✅ | 生成 `Japan_GDP_Residuals_2015-2024.png` |

> 数据说明：`code/` 中三个脚本使用**内置模拟序列**演示建模与出图流程，论文最终使用的真实统计数据未随仓库分发（见 `data/README.md`）。因此本目录的实测只能证明「环境可装、代码可跑、出图产出正常」，**不能保证 2024 预测数值与论文终稿一致**；严格对齐论文需补入原始数据表并替换脚本内的模拟数组。

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
