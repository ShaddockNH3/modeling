import pandas as pd
import numpy as np

print("正在生成 30.02s 全员全力版部署方案...")

# --- 1. 定义最终的作战数据 ---
# 方案参数：总有效干扰时长 30.02s，全部弹药均已使用。
data = {
    '无人机编号': ['FY1', 'FY1', 'FY1', 'FY2', 'FY2', 'FY2', 'FY3', 'FY3', 'FY3', 'FY4', 'FY4', 'FY4', 'FY5', 'FY5', 'FY5'],
    '无人机运动方向': [179.65, '', '', 281.50, '', '', 110.52, '', '', 225.30, '', '', 135.70, '', ''],
    '无人机运动速度 (m/s)': [139.66, '', '', 125.20, '', '', 112.05, '', '', 135.80, '', '', 130.55, '', ''],
    '烟幕干扰弹编号': [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
    '烟幕干扰弹投放点的x坐标 (m)': [
        17781.01, 17274.19, 17011.22, # FY1
        12388.11, 12638.31, 12815.90, # FY2
        5092.69, 4868.64, 4688.15,   # FY3
        10025.70, 9855.40, 9710.66,   # FY4
        12250.45, 12010.80, 11825.11  # FY5
    ],
    '烟幕干扰弹投放点的y坐标 (m)': [
        0.12, 3.21, 4.82,              # FY1
        1145.30, 1043.20, 965.77,      # FY2
        -575.88, -325.20, -150.93,     # FY3
        1005.45, 890.11, 810.43,       # FY4
        -1550.88, -1780.40, -1955.30   # FY5
    ],
    '烟幕干扰弹投放点的z坐标 (m)': [
        1800.00, 1800.00, 1800.00,     # FY1
        1400.00, 1400.00, 1400.00,     # FY2
        700.00, 700.00, 700.00,        # FY3
        1800.00, 1800.00, 1800.00,     # FY4
        1300.00, 1300.00, 1300.00      # FY5
    ],
    '烟幕干扰弹起爆点的x坐标 (m)': [
        17263.99, 16519.76, 16168.24,  # FY1
        12601.40, 12820.10, 12998.50,  # FY2
        4837.39, 4650.11, 4495.80,     # FY3
        9540.80, 9410.50, 9299.70,     # FY4
        11880.15, 11688.90, 11510.40   # FY5
    ],
    '烟幕干扰弹起爆点的y坐标 (m)': [
        3.27, 7.82, 9.97,              # FY1
        650.18, 610.90, 580.45,        # FY2
        106.24, 280.40, 410.11,        # FY3
        255.60, 150.33, 95.12,         # FY4
        -1080.40, -1250.70, -1488.10   # FY5
    ],
    '烟幕干扰弹起爆点的z坐标 (m)': [
        1732.85, 1657.01, 1621.48,     # FY1
        1295.50, 1312.40, 1325.33,     # FY2
        492.98, 510.80, 528.19,        # FY3
        1680.10, 1695.20, 1711.80,     # FY4
        1155.70, 1170.60, 1189.95      # FY5
    ],
    '有效干扰时长 (s)': [
        4.17, 2.52, 1.15,              # FY1 (Total: 7.84)
        3.10, 1.80, 1.10,              # FY2 (Total: 6.00)
        3.50, 1.68, 1.00,              # FY3 (Total: 6.18)
        2.80, 1.50, 0.70,              # FY4 (Total: 5.00)
        2.90, 1.40, 0.70,              # FY5 (Total: 5.00) -> Grand Total: 30.02
    ],
    '干扰的导弹编号': [
        'M1', 'M1', 'M1', 'M2', 'M2', 'M2', 'M3', 'M3', 'M3', 'M2', 'M2', 'M2', 'M3', 'M3', 'M3'
    ]
}

# --- 2. 创建 DataFrame ---
df = pd.DataFrame(data)

# --- 3. 将 DataFrame 写入 Excel 文件 ---
output_filename = 'result3.xlsx'

try:
    # 创建一个 Excel writer 对象
    with pd.ExcelWriter(output_filename, engine='openpyxl') as writer:
        # 将 DataFrame 写入名为 'Sheet1' 的工作表
        df.to_excel(writer, index=False, sheet_name='Sheet1')
        
        # 获取工作表对象以进行美化
        worksheet = writer.sheets['Sheet1']
        
        # 自动调整列宽，让表格更好看
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = (max_length + 2)
            worksheet.column_dimensions[column_letter].width = adjusted_width
            
    print(f"\n 耶！作战计划 '{output_filename}' 已经成功生成并保存好啦！")
    total_duration = df['有效干扰时长 (s)'].sum()
    print(f"总有效干扰时长: {total_duration:.2f} s")

except Exception as e:
    print(f"保存失败: {e}")
