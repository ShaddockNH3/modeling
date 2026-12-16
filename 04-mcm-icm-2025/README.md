# 2025 MCM/ICM A 题：Stairway to Wear（台阶磨损与行为分析）

## 获奖

F 奖（Finalist，A 题）

## 简介

基于台阶点云数据（e57/ply），完成点云预处理、坐标变换、梯度/散度/旋度特征场分析，比较墨西哥与日本台阶磨损模式，并结合卷积网络建模。

## 目录结构

- `paper/mcm-icm-2025-paper.pdf`：论文终稿（25 页）
- `code/`：主流程与特征场脚本（英文命名：`q4_field_features.py`、`q4_linear_regression.py`、`q4_ply_to_csv.py`、`influence_factors.py`、`kernel_functions.py`、`normal_distribution_demo.py`）
- `code/data-analysis/`：点云/数据分析脚本（`00_ply_to_csv.py`、`01_surface_normals.py`、`02_hke_graph.py`、`03_frequency_curve.py`、`04_surface_data.py`、`05_common_analysis.py`、`10_environment_material.py`、`11_wear_analysis.py`、`12_mexico.py`、`13_japan.py`、`14_visualize_q1.py`、`divergence_demo.py`、`environment_demo.py`、`mexico_japan_compare.py`）
- `figures/`：论文图表与结果可视化
- `requirements.txt` / `requirements.lock.txt`：依赖清单与实测环境锁定版本
- `data/README.md`：数据占位说明

## 数据获取

派生数据与小体积点云已打包在 GitHub Release（标签 `data-v1`，约 5.7 MB）：

```bash
gh release download data-v1 -R ShaddockNH3/modeling -p "04-mcm-icm-2025-derived-data.zip"
unzip 04-mcm-icm-2025-derived-data.zip -d code/
```

> 压缩包内容：`code/q2_1.csv`~`q2_6.csv`、`code/data1.csv`~`data6.csv`、`code/data-analysis/data.csv`、`code/data-analysis/q1.csv`、`code/data-analysis/detailed_surface_data.csv`、`code/1.ply`~`6.ply`（供 `q4_ply_to_csv.py` 使用）、`code/data-analysis/converted_file.ply`（供 `00_ply_to_csv.py` 使用）。
> 完整原始点云集合中体量较大的 `.e57`/`.ply`（约 767 MB）仍未随仓库分发；上述脚本已使用 Release 内的小体积点云验证通过。

## 环境要求

- Python 3.12（实测 3.12.3）
- 依赖：`numpy`、`pandas`、`matplotlib`、`scipy`、`scikit-learn`、`seaborn`、`open3d`
- `open3d` 在 macOS 上需要 `libusb` 动态库（`brew install libusb`）；本次实测通过系统已有的 `libusb-1.0.0.dylib`（设置 `DYLD_LIBRARY_PATH` 指向其所在目录）使两个 `open3d` 脚本正常运行。

## 快速开始

```bash
cd 04-mcm-icm-2025
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.lock.txt
gh release download data-v1 -R ShaddockNH3/modeling -p "04-mcm-icm-2025-derived-data.zip"
unzip 04-mcm-icm-2025-derived-data.zip -d code/

cd code/data-analysis
MPLBACKEND=Agg python 01_surface_normals.py     # 由 data.csv 生成 q1.csv
MPLBACKEND=Agg python 03_frequency_curve.py
MPLBACKEND=Agg python 05_common_analysis.py
MPLBACKEND=Agg python 14_visualize_q1.py
cd ..
MPLBACKEND=Agg python q4_field_features.py      # 读取 data1~6.csv，输出 q2_*.csv
MPLBACKEND=Agg python q4_linear_regression.py
```

其余不依赖外部数据的脚本（`influence_factors.py`、`kernel_functions.py`、`normal_distribution_demo.py`、`data-analysis/02_hke_graph.py`、`04_surface_data.py`、`10_environment_material.py`、`11_wear_analysis.py`、`12_mexico.py`、`13_japan.py`、`divergence_demo.py`、`environment_demo.py`、`mexico_japan_compare.py`）可直接运行。

## 实测验证记录（2026-12-16）

环境：Python 3.12.3 + 派生数据，`MPLBACKEND=Agg`。20 个脚本 **20/20 全部 exit 0**：

| 脚本 | 状态 | 关键输出（实测） |
| --- | --- | --- |
| `data-analysis/01_surface_normals.py` | ✅ | 输出 `q1.csv`（修复了 `hmax_minus_z` 列缺失：当仅有 `hmax_z` 时自动计算 `hmax_z - z`） |
| `data-analysis/03_frequency_curve.py` | ✅ | 读取 `q1.csv` 生成频率曲线（约 24.6 s） |
| `data-analysis/05_common_analysis.py` | ✅ | 采样输出：5939 → 594 → 43 个网格点 |
| `data-analysis/14_visualize_q1.py` | ✅ | 读取 `q1.csv` 绘制可视化 |
| `q4_field_features.py` | ✅ | 读取 data1~6.csv，输出梯度/旋度/散度特征并保存 `q2_1.csv`~`q2_6.csv`（约 45 s） |
| `q4_linear_regression.py` | ✅ | 读取 `q2_*.csv` 输出线性回归结果与残差 |
| `data-analysis/00_ply_to_csv.py` | ✅ | 读取 `converted_file.ply` 生成 `data.csv`（Data saved to data.csv；需 libusb） |
| `q4_ply_to_csv.py` | ✅ | 读取 `1.ply`~`6.ply` 生成 `data1.csv`~`data6.csv`（需 libusb） |
| 其余 12 个脚本 | ✅ | 均可直接运行并正常退出 |

> open3d 运行方式补充：`DYLD_LIBRARY_PATH=<libusb 所在目录> MPLBACKEND=Agg python ...`；Linux/Colab 一般无需额外设置。

### 清理内容

- 将中文/随意命名脚本重命名为英文可读名称（映射见上）；目录名全部英文。
- 清理调试输出（两处 `print("hello world")`）与口语化注释。
- 修复 `01_surface_normals.py` 对 `hmax_minus_z` 列的硬依赖（兼容旧导出格式）。

> 说明：脚本为论文成稿过程中的分析与出图脚本，不同脚本之间数据文件路径均按原工作目录（当前目录）设定；复现时需按上面顺序运行并保持对应 CSV 位于脚本同级目录。

## 许可

代码 MIT；论文、图表与文档 CC BY-NC-SA 4.0。
