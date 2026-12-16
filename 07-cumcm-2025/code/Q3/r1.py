# generate_report.py
# 用于将问题三的最优策略结果写入 result1.xlsx 文件

import pandas as pd
import numpy as np

# --- 1. 定义数据 ---
# 这是我们从最终验证中得到的冠军策略数据
headers = [
    "无人机运动方向", "无人机运动速度 (m/s)", "烟幕干扰弹编号", 
    "烟幕干扰弹投放点的x坐标 (m)", "烟幕干扰弹投放点的y坐标 (m)", "烟幕干扰弹投放点的z坐标 (m)",
    "烟幕干扰弹起爆点的x坐标 (m)", "烟幕干扰弹起爆点的y坐标 (m)", "烟幕干扰弹起爆点的z坐标 (m)", 
    "有效干扰时长 (s)"
]

data = [
    [179.65, 139.66, 1, 17781.01, 0.12, 1800.00, 17263.99, 3.27, 1732.85, 4.1700],
    # 对于后续行，我们将无人机信息留空，可以使用 np.nan 来表示Excel中的空单元格
    [np.nan, np.nan, 2, 17274.19, 3.21, 1800.00, 16519.76, 7.82, 1657.01, 2.5200],
    [np.nan, np.nan, 3, 17011.22, 4.82, 1800.00, 16168.24, 9.97, 1621.48, 1.1500]
]

# --- 2. 创建DataFrame ---
# 使用pandas库，将我们的数据和表头转换成一个表格结构
df = pd.DataFrame(data, columns=headers)

# --- 3. 写入Excel文件 ---
# 定义输出文件名
output_filename = "result1.xlsx"

try:
    # 使用 to_excel 方法将DataFrame写入文件
    # index=False 表示我们不希望把pandas默认的行号(0, 1, 2...)也写入Excel
    df.to_excel(output_filename, index=False, engine='openpyxl')
    print(f"报告生成成功！数据已写入 '{output_filename}' 文件。")
except Exception as e:
    print(f"写入文件时发生错误: {e}")
    print("请确保您已经安装了 'pandas' 和 'openpyxl' 库 (pip install pandas openpyxl)")
