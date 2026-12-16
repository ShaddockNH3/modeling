# 数据占位说明

本目录仅作占位，**不包含**原始赛题附件与数据（版权归竞赛主办方所有）。

2025 电工杯 A 题复现所需的输入数据已打包在 GitHub Release（标签 `data-v1`，约 23 MB）：

```bash
gh release download data-v1 -R ShaddockNH3/modeling -p "06-electrical-cup-2025-data.zip"
cd 06-electrical-cup-2025
unzip ../06-electrical-cup-2025-data.zip -d code/
```

解压后会在 `code/` 下补齐：

- `problem1/stanford/`：`2017_pv_raw.csv`、`testproblem1.xlsx`、`problem1_need.xlsx`
- `problem1/school/`：`testproblem1.csv`（脚本在缺少 `1_normalization_train.csv` 时以它作为兼容回退）
- `problem2/problem2_all.xlsx`
- `problem3/`：`problem3_all.xlsx`、`weather_data.xlsx`、`normalized_weather_data.xlsx`
- `problem4/`：`problem4_all.xlsx`、`2017_pv_raw.csv`、`weather_XG.xlsx`、`normalized_weather_idw.xlsx`、`normalized_weather_LR.xlsx`、`normalized_weather_XG.xlsx`、`problem4_weather_data/1~9_weather_data.xlsx`
- `error-analysis/results.xlsx`：含 `all` / `day` 工作表（取自原始工作区 `errer/results_5_26.xlsx`）

说明：官方赛题 PDF 与完整训练数据未入库；本数据包为复现脚本所需的最小输入集合。
