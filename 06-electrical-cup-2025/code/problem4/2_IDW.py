import pandas as pd
import numpy as np
import os
from math import radians, sin, cos, sqrt, atan2

# --- 文件路径和全局设定 ---
BASE_WEATHER_DATA_FOLDER = 'problem4_weather_data/' # 存放9个天气文件的文件夹
FILE_PREFIX = '_weather_data.xlsx' # 文件名除了数字外的部分
OUTPUT_IDW_EXCEL_PATH = os.path.join(BASE_WEATHER_DATA_FOLDER, 'fused_weather_by_idw.xlsx')

# 源数据点坐标 (纬度, 经度) - 数据1是我们的目标点（光伏电站）
# 主人提供的顺序是：1是电站，2-9是周边。IDW时，我们会用2-9来估算1的位置。
# 但为了让输出文件代表电站位置的天气，我们最终会生成针对数据1坐标的IDW值。
SOURCE_COORDS = {
    1: (37.42, 122.17), # 光伏电站 (目标点)
    2: (36.42, 121.17),
    3: (36.42, 122.17),
    4: (36.42, 123.17),
    5: (37.42, 121.17),
    6: (37.42, 123.17),
    7: (38.42, 121.17),
    8: (38.42, 122.17),
    9: (38.42, 123.17),
}
TARGET_POINT_ID = 1 # 我们要为数据点1（光伏电站）的位置估算天气
REFERENCE_POINT_IDS = list(range(2, 10)) # 用数据点2到9作为参考点

IDW_POWER_K = 2 # IDW公式中的幂指数k

SHEET_NAMES = ['1h', '1d'] # 要处理的工作表名
COLUMN_TO_IGNORE = 'weather_code (wmo code)' # 这个列不参与IDW，直接取目标点的

def haversine_distance(lat1, lon1, lat2, lon2):
    """计算两个经纬度点之间的球面距离 (公里)"""
    R = 6371.0  # 地球平均半径 (公里)

    lat1_rad = radians(lat1)
    lon1_rad = radians(lon1)
    lat2_rad = radians(lat2)
    lon2_rad = radians(lon2)

    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad

    a = sin(dlat / 2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    distance = R * c
    return distance

def idw_interpolate(target_coords, reference_coords_map, reference_values_map, power_k=2):
    """
    执行IDW插值。
    target_coords: (lat, lon) 目标点的坐标。
    reference_coords_map: {point_id: (lat, lon)} 参考点坐标字典。
    reference_values_map: {point_id: value} 参考点数值字典。
    power_k: IDW的幂指数。
    """
    numerator = 0.0
    denominator = 0.0
    
    # 确保 reference_values_map 中的键也存在于 reference_coords_map
    valid_points_for_idw = 0

    for point_id, ref_value in reference_values_map.items():
        if pd.isna(ref_value): # 跳过NaN值
            continue
        
        ref_coords = reference_coords_map.get(point_id)
        if ref_coords is None:
            print(f"喵呜警告：找不到参考点 {point_id} 的坐标，将跳过此点进行IDW。")
            continue

        dist = haversine_distance(target_coords[0], target_coords[1], ref_coords[0], ref_coords[1])

        if dist == 0: # 如果目标点恰好是某个参考点 (理论上不应发生在此场景，因为我们用2-9估算1)
                      # 或者如果多个参考点在同一位置 (不太可能)
                      # 为避免除零，如果距离为0，直接返回该点的值（或处理冲突）
                      # 在本场景，如果dist=0意味着目标点就是某个参考点，这对于用2-9估算1来说不适用
                      # 但如果k很大，dist很小，权重会非常大。
                      # 对于IDW，如果一个参考点与目标点距离极小，它应该主导结果。
                      # 为避免除零，给一个极小距离值
            dist = 1e-6 
            
        weight = 1.0 / (dist ** power_k)
        numerator += ref_value * weight
        denominator += weight
        valid_points_for_idw +=1
        
    if denominator == 0 or valid_points_for_idw == 0: # 如果所有参考点值都是NaN或没有有效参考点
        return np.nan 
    return numerator / denominator

def process_all_weather_files_with_idw():
    """
    读取所有9个天气文件，对每个时间点和每个数值变量执行IDW插值，
    生成代表光伏电站位置（数据1的位置）的融合天气数据。
    """
    print("喵~ 开始施展IDW天气融合魔法！")
    
    target_coordinates = SOURCE_COORDS[TARGET_POINT_ID]
    reference_coordinates = {pid: SOURCE_COORDS[pid] for pid in REFERENCE_POINT_IDS}

    # 用于存储最终融合结果的字典，键是工作表名，值是DataFrame
    fused_data_sheets = {}

    # 我们需要一个“模板”DataFrame的索引和列结构，可以从数据文件1中获取
    # 但因为数据文件1的值我们是要估算的，所以我们只用它的时间和weather_code
    try:
        df_template_file_path = os.path.join(BASE_WEATHER_DATA_FOLDER, f"{TARGET_POINT_ID}{FILE_PREFIX}")
        if not os.path.exists(df_template_file_path):
            raise FileNotFoundError(f"喵呜！找不到目标点（数据1）的天气文件 '{df_template_file_path}' 作为模板！")
        
        xls_template = pd.ExcelFile(df_template_file_path)
    except Exception as e:
        print(f"喵呜！读取模板文件时出错：{e}")
        return

    for sheet_name in SHEET_NAMES: # 分别处理 '1h' 和 '1d'
        print(f"\n--- 正在处理工作表: '{sheet_name}' ---")
        if sheet_name not in xls_template.sheet_names:
            print(f"喵呜警告：模板文件中找不到工作表 '{sheet_name}'，跳过此表。")
            continue
            
        df_target_template = pd.read_excel(xls_template, sheet_name=sheet_name)
        if 'time' not in df_target_template.columns:
            raise KeyError(f"喵呜！模板文件工作表 '{sheet_name}' 中找不到 'time' 列！")
        df_target_template['time'] = pd.to_datetime(df_target_template['time'])
        df_target_template.set_index('time', inplace=True)
        
        # 初始化结果DataFrame，结构与模板一致，但数值为空，稍后填充IDW结果
        df_fused_sheet = pd.DataFrame(index=df_target_template.index)

        # 读取所有参考点（数据2到9）的当前工作表数据
        all_reference_dfs_current_sheet = {}
        for ref_id in REFERENCE_POINT_IDS:
            file_path = os.path.join(BASE_WEATHER_DATA_FOLDER, f"{ref_id}{FILE_PREFIX}")
            try:
                if not os.path.exists(file_path):
                    print(f"喵呜警告：找不到参考点 {ref_id} 的天气文件 '{file_path}'，将忽略此数据源。")
                    continue
                xls_ref = pd.ExcelFile(file_path)
                if sheet_name in xls_ref.sheet_names:
                    df_ref = pd.read_excel(xls_ref, sheet_name=sheet_name)
                    if 'time' not in df_ref.columns:
                         print(f"喵呜警告：参考点 {ref_id} 的文件 '{file_path}' 工作表 '{sheet_name}' 中找不到 'time' 列，跳过。")
                         continue
                    df_ref['time'] = pd.to_datetime(df_ref['time'])
                    df_ref.set_index('time', inplace=True)
                    all_reference_dfs_current_sheet[ref_id] = df_ref
                else:
                    print(f"喵呜警告：参考点 {ref_id} 的文件 '{file_path}' 中找不到工作表 '{sheet_name}'。")
            except Exception as e:
                print(f"喵呜！读取参考点 {ref_id} 的文件 '{file_path}' 时出错：{e}")
        
        if not all_reference_dfs_current_sheet:
            print(f"喵呜！没有成功加载任何参考点数据用于工作表 '{sheet_name}' 的IDW计算！")
            fused_data_sheets[f"{sheet_name}_idw_fused"] = df_target_template # 保存原始模板以防万一
            continue

        # 确定要进行IDW的数值列 (以模板文件的列为准，排除忽略列)
        # 同时确保这些列也存在于至少一个参考文件中，否则没法插值
        numeric_cols_for_idw = []
        for col in df_target_template.columns:
            if col.lower() != COLUMN_TO_IGNORE.lower() and pd.api.types.is_numeric_dtype(df_target_template[col]):
                # 检查此列是否存在于任何一个已加载的参考DataFrame中
                col_exists_in_any_ref = any(col in ref_df.columns for ref_df in all_reference_dfs_current_sheet.values())
                if col_exists_in_any_ref:
                    numeric_cols_for_idw.append(col)
                else:
                    print(f"喵~ 列 '{col}' 在所有参考数据中均未找到，将不进行IDW插值，直接使用模板值（如果有）。")
                    if col in df_target_template.columns: # 直接复制模板（数据1）的值
                         df_fused_sheet[col] = df_target_template[col]


        print(f"  将对以下数值列进行IDW插值: {numeric_cols_for_idw}")

        # 直接复制非IDW列（比如 weather_code）从目标点（数据1）的模板
        if COLUMN_TO_IGNORE in df_target_template.columns:
            df_fused_sheet[COLUMN_TO_IGNORE] = df_target_template[COLUMN_TO_IGNORE]
        else:
            print(f"喵呜警告：列 '{COLUMN_TO_IGNORE}' 在模板文件中不存在，将不会出现在融合结果中。")


        # 对每个时间点进行IDW插值
        for timestamp_idx, _ in enumerate(df_target_template.index):
            current_timestamp = df_target_template.index[timestamp_idx]
            if (timestamp_idx + 1) % (len(df_target_template.index) // 10 if len(df_target_template.index) > 10 else 1) == 0 : # 打印进度
                 print(f"    正在处理工作表 '{sheet_name}' 的时间点: {current_timestamp} ({timestamp_idx+1}/{len(df_target_template.index)})")

            for col_to_interpolate in numeric_cols_for_idw:
                reference_values_at_ts = {}
                actual_ref_points_for_this_col_ts = {} # 存储实际用于当前插值的参考点坐标

                for ref_id, ref_df in all_reference_dfs_current_sheet.items():
                    if col_to_interpolate in ref_df.columns and current_timestamp in ref_df.index:
                        reference_values_at_ts[ref_id] = ref_df.loc[current_timestamp, col_to_interpolate]
                        actual_ref_points_for_this_col_ts[ref_id] = reference_coordinates[ref_id] # 使用预存的坐标
                    # else: 即使某个参考点没有这个时间或列，IDW函数内部会跳过NaN

                if reference_values_at_ts: # 确保至少有一个参考值
                    # 使用 actual_ref_points_for_this_col_ts 作为坐标图，因为它只包含有值的点
                    idw_value = idw_interpolate(target_coordinates, 
                                                actual_ref_points_for_this_col_ts, 
                                                reference_values_at_ts, 
                                                power_k=IDW_POWER_K)
                    df_fused_sheet.loc[current_timestamp, col_to_interpolate] = idw_value
                else: # 如果所有参考点都没有这个时间或列的数据，则为NaN
                    df_fused_sheet.loc[current_timestamp, col_to_interpolate] = np.nan
        
        # 对于那些没有被IDW插值的数值列（因为可能不存在于参考数据中），我们之前已经从模板复制了
        # 如果主人希望对这些列也进行填充（比如用数据1的原始值），确保上面的逻辑覆盖到
        # 当前逻辑是：如果某列要IDW但参考数据没有，则为NaN；如果不IDW且模板有，则为模板值。

        fused_data_sheets[f"{sheet_name}_idw_fused"] = df_fused_sheet.copy() # 保存当前sheet的融合结果
        print(f"  工作表 '{sheet_name}' 处理完成！")

    # 将所有融合后的工作表保存到一个新的Excel文件
    if fused_data_sheets:
        print(f"\n喵~ 正在将所有融合后的天气数据保存到: {OUTPUT_IDW_EXCEL_PATH}")
        with pd.ExcelWriter(OUTPUT_IDW_EXCEL_PATH) as writer:
            for sheet_name_out, df_out in fused_data_sheets.items():
                # 在保存前，可以把索引（原来的time列）变回普通列，如果需要的话
                df_out.reset_index().to_excel(writer, sheet_name=sheet_name_out, index=False)
        print("所有融合天气数据已成功保存！主人快去看看吧！")
    else:
        print("喵呜~ 没有任何工作表被成功处理和融合，未生成输出文件。")


if __name__ == "__main__":
    # 确保文件夹存在
    if not os.path.isdir(BASE_WEATHER_DATA_FOLDER):
        print(f"喵呜！错误！找不到天气数据文件夹: '{BASE_WEATHER_DATA_FOLDER}'")
        print("请主人先创建这个文件夹，并把9个weather_data.xlsx文件放进去哦！")
    else:
        # 检查是否至少有数据文件1（模板）和至少一个其他数据文件
        path_data1 = os.path.join(BASE_WEATHER_DATA_FOLDER, f"{TARGET_POINT_ID}{FILE_PREFIX}")
        found_other_data = any(os.path.exists(os.path.join(BASE_WEATHER_DATA_FOLDER, f"{i}{FILE_PREFIX}")) for i in REFERENCE_POINT_IDS)
        
        if not os.path.exists(path_data1):
            print(f"喵呜！错误！找不到目标点（数据1）的天气文件 '{path_data1}' 作为模板！")
        elif not found_other_data:
            print(f"喵呜！错误！找不到任何参考点（数据2-9）的天气文件用于IDW插值！")
        else:
            process_all_weather_files_with_idw()