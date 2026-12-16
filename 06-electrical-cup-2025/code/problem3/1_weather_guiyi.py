import pandas as pd
import numpy as np # 导入numpy是为了后面选择数值列
from sklearn.preprocessing import MinMaxScaler

# --- 请主人在这里确认或修改你的文件名和表名 ---
input_excel_path = 'weather_data.xlsx' # 包含Sheet1和Sheet2的Excel文件名
output_excel_path = 'normalized_multi_sheet_data.xlsx' # 新文件名，保存归一化后的结果

sheet_names_to_process = {
    '1h': '1h_normalized', # 原始表名 -> 输出表名
    '1d': '1d_normalized'  # 原始表名 -> 输出表名
    # 如果主人的表名不同，请在这里修改哦！
}

# --- 要排除在归一化之外的列名 (对所有表都适用) ---
# 'weather_code (wmo code)' 不参与归一化
# 时间列 (比如 'time' 或 'date') 通常也不会进行这种数值归一化
columns_to_exclude_from_scaling = ['time', 'date', 'weather_code (wmo code)'] 
# !!! 重要：请主人确保这里的列名与您Excel中不想归一化的列的常见名称一致 !!!
# 代码会自动检查列是否存在，并尝试不区分大小写匹配排除

try:
    # 1. 读取Excel文件中的所有指定工作表
    print(f"喵~ 正在读取Excel文件: {input_excel_path} 中的工作表...")
    # 使用 sheet_name=None 读取所有表，或者指定表名列表
    try:
        xls = pd.ExcelFile(input_excel_path)
        loaded_sheets = {}
        for original_sheet_name in sheet_names_to_process.keys():
            if original_sheet_name in xls.sheet_names:
                loaded_sheets[original_sheet_name] = pd.read_excel(xls, sheet_name=original_sheet_name)
                print(f"  已成功读取工作表: '{original_sheet_name}'")
            else:
                print(f"  喵呜~ 在Excel文件中找不到名为 '{original_sheet_name}' 的工作表，将跳过它。")
        if not loaded_sheets:
            raise ValueError("喵呜！没有成功读取任何指定的工作表！请检查Excel文件名和表名。")
    except FileNotFoundError:
        print(f"喵呜！找不到文件 '{input_excel_path}'，主人快检查一下文件名和路径对不对呀？")
        exit() # 如果文件都找不到，就不用继续了

    # 准备一个Excel写入器，方便把处理后的多个sheet写入同一个新文件
    with pd.ExcelWriter(output_excel_path) as writer:
        # 2. 循环处理每个加载进来的工作表
        for original_sheet_name, df_original in loaded_sheets.items():
            print(f"\n--- 正在处理工作表: '{original_sheet_name}' ---")
            df_normalized_sheet = df_original.copy() # 创建副本进行操作
            print("原始数据前几行：")
            print(df_normalized_sheet.head())

            # 2a. （可选但推荐）处理时间列 (假设名为 'time' 或 'date')
            time_col_found = None
            for potential_time_col in ['time', 'date']: # 检查常见的日期列名
                if potential_time_col in df_normalized_sheet.columns:
                    time_col_found = potential_time_col
                    break
            
            if time_col_found:
                print(f"\n喵~ 正在将 '{time_col_found}' 列转换为日期时间格式...")
                try:
                    df_normalized_sheet[time_col_found] = pd.to_datetime(df_normalized_sheet[time_col_found])
                    print(f"'{time_col_found}' 列已成功转换为日期时间格式！")
                except Exception as e:
                    print(f"喵呜~ '{time_col_found}' 列转换失败: {e}。请检查其格式。")
            
            # 2b. 找出需要进行归一化的数值列
            columns_to_scale_this_sheet = []
            for col in df_normalized_sheet.columns:
                is_excluded = False
                for exclude_pattern in columns_to_exclude_from_scaling:
                    if exclude_pattern.lower() in col.lower(): # 不区分大小写匹配
                        is_excluded = True
                        break
                if not is_excluded:
                    if pd.api.types.is_numeric_dtype(df_normalized_sheet[col]):
                        columns_to_scale_this_sheet.append(col)
                    else:
                        print(f"喵~ 列 '{col}' 在工作表 '{original_sheet_name}' 中不是数值类型，将不会被归一化。")
                else:
                    print(f"喵~ 列 '{col}' 在工作表 '{original_sheet_name}' 中因为在排除列表里，将不会被归一化。")

            if not columns_to_scale_this_sheet:
                print(f"喵呜！在工作表 '{original_sheet_name}' 中没有找到可以进行归一化的数值列。")
            else:
                print(f"\n喵~ 在工作表 '{original_sheet_name}' 中，将对以下列进行Min-Max归一化: {columns_to_scale_this_sheet}")

                # 2c. 初始化MinMaxScaler
                scaler = MinMaxScaler(feature_range=(0, 1))

                # 2d. 对当前工作表选定的列应用归一化 (fit_transform)
                # 注意：这里是对当前工作表的数据独立进行fit和transform
                df_normalized_sheet[columns_to_scale_this_sheet] = scaler.fit_transform(df_normalized_sheet[columns_to_scale_this_sheet])
                
                print(f"\n工作表 '{original_sheet_name}' Min-Max归一化完成！查看归一化后数据前几行：")
                print(df_normalized_sheet.head())

            # 3. 将处理后的当前工作表数据写入新的Excel文件
            output_sheet_name_for_this_df = sheet_names_to_process.get(original_sheet_name, original_sheet_name + "_normalized")
            df_normalized_sheet.to_excel(writer, sheet_name=output_sheet_name_for_this_df, index=False)
            print(f"喵~ 工作表 '{original_sheet_name}' 的处理结果已准备写入到新文件的 '{output_sheet_name_for_this_df}' 工作表。")

    print(f"\n\n🎉 喵~ 所有指定工作表处理完毕，结果已美美地保存到: {output_excel_path}，主人快去看看吧！")

except ValueError as ve: # 捕获我们自己抛出的ValueError
    print(ve)
except Exception as e:
    print(f"喵呜！发生了一个意料之外的错误：{e}")
    import traceback
    traceback.print_exc()