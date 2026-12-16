# problem4_multilinear_regression_fusion.py

import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split # 用于可能的模型验证，但这里直接用全部数据训练和预测
from sklearn.impute import SimpleImputer # 用于处理特征中的缺失值

# --- 文件路径和全局设定 ---
BASE_WEATHER_DATA_FOLDER = 'problem4_weather_data/'
FILE_PREFIX = '_weather_data.xlsx'
OUTPUT_MLR_EXCEL_PATH = os.path.join(BASE_WEATHER_DATA_FOLDER, 'weather_LR.xlsx')

TARGET_POINT_ID = 1 # 数据1是我们的目标点（光伏电站）
REFERENCE_POINT_IDS = list(range(2, 10)) # 数据点2到9作为回归模型的输入特征

SHEET_NAMES = ['1h', '1d']
COLUMN_TO_IGNORE = 'weather_code (wmo code)' # 这个列不参与回归，直接取目标点的

def train_and_predict_variable_with_mlr(variable_name, all_dfs_current_sheet):
    """
    针对单个气象变量，训练一个多点线性回归模型并进行预测。
    all_dfs_current_sheet: 包含9个DataFrame的列表，df[0]是目标点(数据1)，df[1:]是参考点(数据2-9)。
    """
    print(f"    正在为变量 '{variable_name}' 训练和预测...")
    
    df_target = all_dfs_current_sheet[0] # 数据1是目标
    dfs_reference = all_dfs_current_sheet[1:] # 数据2-9是特征源

    # 准备目标y (来自数据1)
    if variable_name not in df_target.columns:
        print(f"      喵呜警告：目标变量 '{variable_name}' 在数据文件1中不存在，跳过此变量。")
        return None # 或者返回一个全NaN的Series
    y_series = df_target[variable_name].copy()

    # 准备特征X (来自数据2到数据9的同一个变量)
    feature_df_list = []
    feature_col_names = []
    for i, ref_df in enumerate(dfs_reference):
        source_id = REFERENCE_POINT_IDS[i] # 获取真实的源ID (2到9)
        if variable_name in ref_df.columns:
            # 为特征列命名以区分来源，例如 'var_src2', 'var_src3'
            feature_col_name = f"{variable_name}_src{source_id}"
            feature_df_list.append(ref_df[variable_name].rename(feature_col_name))
            feature_col_names.append(feature_col_name)
        else:
            # 如果某个参考文件缺少这个变量，我们可以创建一个全NaN的列，后续用imputer处理
            print(f"      喵呜提示：参考数据源 {source_id} 缺少变量 '{variable_name}'，将创建NaN列。")
            # 需要一个与y_series索引对齐的NaN序列
            nan_series = pd.Series(np.nan, index=y_series.index, name=f"{variable_name}_src{source_id}")
            feature_df_list.append(nan_series)
            feature_col_names.append(f"{variable_name}_src{source_id}")


    if not feature_df_list:
        print(f"      喵呜警告：变量 '{variable_name}' 在所有参考数据源中均未找到，无法进行回归，跳过。")
        return y_series # 返回原始目标值，或者None/NaN Series

    X_df = pd.concat(feature_df_list, axis=1)
    
    # 对齐y和X的索引，并处理NaN值
    # 为了训练，我们需要在y非NaN的地方进行
    combined_for_train = X_df.join(y_series.rename('target_y'), how='inner') # 只保留都有数据的行
    y_train = combined_for_train['target_y']
    X_train_raw = combined_for_train[feature_col_names]

    # 清理训练数据中的NaN
    # 1. 如果y_train是NaN，这些行不能用于训练
    valid_y_train_mask = y_train.notna()
    y_train = y_train[valid_y_train_mask]
    X_train_raw = X_train_raw[valid_y_train_mask]

    # 2. 处理X_train_raw中的NaN (例如，用均值填充)
    #    我们应该在完整的X_df上fit_transform imputer，然后用它transform X_train_raw和后续的X_predict
    imputer = SimpleImputer(strategy='mean')
    X_df_imputed = pd.DataFrame(imputer.fit_transform(X_df), columns=X_df.columns, index=X_df.index)
    
    X_train = X_df_imputed.loc[X_train_raw.index] # 从完整填充后的X中取出训练部分

    if X_train.empty or y_train.empty or len(X_train) < len(feature_col_names) + 1 : # 确保有足够数据训练
        print(f"      喵呜警告：变量 '{variable_name}' 清理NaN后没有足够的数据进行训练 ({len(X_train)}行)，将返回原始目标值（如果可用）或NaN。")
        # 可以返回原始的y_series，或者一个全NaN的序列
        return pd.Series(np.nan, index=df_target.index, name=variable_name)


    # 训练线性回归模型
    model = LinearRegression()
    try:
        model.fit(X_train, y_train)
        print(f"      变量 '{variable_name}' 模型训练完成。")
    except Exception as e_fit:
        print(f"      喵呜！变量 '{variable_name}' 模型训练失败: {e_fit}。将返回NaN。")
        return pd.Series(np.nan, index=df_target.index, name=variable_name)

    # 使用训练好的模型对整个时间段的X_df_imputed进行预测
    predicted_values = model.predict(X_df_imputed)
    predicted_series = pd.Series(predicted_values, index=X_df_imputed.index, name=variable_name)
    
    return predicted_series


def process_all_weather_files_with_mlr():
    """
    读取所有9个天气文件，对每个时间点和每个数值变量执行多点线性回归，
    生成代表光伏电站位置（数据1的位置）的融合天气数据。
    """
    print("喵~ 开始施展多点线性回归天气融合魔法！")
    
    fused_data_sheets = {} # 用于存储最终融合结果

    # 1. 先加载所有9个文件的数据到内存中，按sheet和文件ID组织
    all_data_by_sheet_and_id = {sheet_name: {} for sheet_name in SHEET_NAMES}
    
    # 加载数据文件1（目标点/模板）
    target_file_path = os.path.join(BASE_WEATHER_DATA_FOLDER, f"{TARGET_POINT_ID}{FILE_PREFIX}")
    if not os.path.exists(target_file_path):
        raise FileNotFoundError(f"喵呜！找不到目标点（数据1）的天气文件 '{target_file_path}'！")
    xls_target = pd.ExcelFile(target_file_path)

    for sheet_name in SHEET_NAMES:
        if sheet_name not in xls_target.sheet_names:
            print(f"喵呜警告：目标文件1中找不到工作表 '{sheet_name}'，将无法处理此表。")
            continue
        df_target_sheet = pd.read_excel(xls_target, sheet_name=sheet_name)
        if 'time' not in df_target_sheet.columns: 
            raise KeyError(f"目标文件1 '{sheet_name}' 中找不到 'time' 列！")
        df_target_sheet['time'] = pd.to_datetime(df_target_sheet['time'])
        df_target_sheet.set_index('time', inplace=True)
        all_data_by_sheet_and_id[sheet_name][TARGET_POINT_ID] = df_target_sheet

    # 加载参考点（数据2-9）的数据
    for ref_id in REFERENCE_POINT_IDS:
        file_path = os.path.join(BASE_WEATHER_DATA_FOLDER, f"{ref_id}{FILE_PREFIX}")
        if not os.path.exists(file_path):
            print(f"喵呜警告：找不到参考点 {ref_id} 的天气文件 '{file_path}'，将忽略此数据源。")
            continue
        try:
            xls_ref = pd.ExcelFile(file_path)
            for sheet_name in SHEET_NAMES:
                if sheet_name in xls_ref.sheet_names and sheet_name in all_data_by_sheet_and_id: # 确保目标表也存在
                    df_ref_sheet = pd.read_excel(xls_ref, sheet_name=sheet_name)
                    if 'time' not in df_ref_sheet.columns:
                        print(f"喵呜警告：参考点 {ref_id} 文件 '{sheet_name}' 中找不到 'time' 列。")
                        continue
                    df_ref_sheet['time'] = pd.to_datetime(df_ref_sheet['time'])
                    df_ref_sheet.set_index('time', inplace=True)
                    all_data_by_sheet_and_id[sheet_name][ref_id] = df_ref_sheet
        except Exception as e:
            print(f"喵呜！读取参考点 {ref_id} 文件时出错: {e}")

    # 2. 对每个工作表进行处理
    for sheet_name in SHEET_NAMES:
        if TARGET_POINT_ID not in all_data_by_sheet_and_id.get(sheet_name, {}):
            print(f"喵呜！工作表 '{sheet_name}' 在数据文件1中缺失或加载失败，跳过此表。")
            continue
            
        df_target_template = all_data_by_sheet_and_id[sheet_name][TARGET_POINT_ID]
        df_fused_sheet = pd.DataFrame(index=df_target_template.index) # 初始化结果DF
        print(f"\n--- 正在处理工作表: '{sheet_name}' ---")

        # 获取当前工作表所有点的数据列表，确保顺序是 [df_data1, df_data2, ..., df_data9]
        # 其中 df_data1 是我们用y的，df_data2-9 是我们用X的
        # 我们把TARGET_POINT_ID放到列表第一个位置
        current_sheet_dfs_ordered = [all_data_by_sheet_and_id[sheet_name].get(TARGET_POINT_ID)]
        for ref_id in REFERENCE_POINT_IDS:
            current_sheet_dfs_ordered.append(all_data_by_sheet_and_id[sheet_name].get(ref_id, pd.DataFrame(index=df_target_template.index))) # 如果某个参考文件缺失，用空DF（带索引）


        # 确定要进行回归的数值列
        numeric_cols_for_mlr = []
        for col in df_target_template.columns:
            if col.lower() != COLUMN_TO_IGNORE.lower() and pd.api.types.is_numeric_dtype(df_target_template[col]):
                # 确保此列也存在于至少一个参考文件中，才有意义去构建X
                col_exists_in_any_ref = any(
                    col in ref_df.columns for ref_df in current_sheet_dfs_ordered[1:] if ref_df is not None and not ref_df.empty
                )
                if col_exists_in_any_ref:
                    numeric_cols_for_mlr.append(col)
                else: # 如果参考文件中都没有这个数值列，就直接用数据1的原始值
                    print(f"喵~ 列 '{col}' 在所有参考数据中均未找到，将直接使用数据文件1的原始值。")
                    if col in df_target_template.columns:
                         df_fused_sheet[col] = df_target_template[col]
        
        print(f"  将对以下数值列进行多点线性回归预测: {numeric_cols_for_mlr}")

        # 直接复制非回归列（比如 weather_code）从目标点（数据1）
        if COLUMN_TO_IGNORE in df_target_template.columns:
            df_fused_sheet[COLUMN_TO_IGNORE] = df_target_template[COLUMN_TO_IGNORE]
        else:
            print(f"喵呜警告：列 '{COLUMN_TO_IGNORE}' 在数据文件1中不存在，将不会出现在融合结果中。")

        # 对每个数值列训练模型并预测
        for var_name in numeric_cols_for_mlr:
            predicted_series = train_and_predict_variable_with_mlr(var_name, current_sheet_dfs_ordered)
            if predicted_series is not None:
                df_fused_sheet[var_name] = predicted_series
            else: # 如果预测失败，可以考虑用原始值填充或留空
                print(f"喵呜！变量 '{var_name}' 预测失败，将尝试使用数据文件1的原始值（如果存在）。")
                if var_name in df_target_template.columns:
                    df_fused_sheet[var_name] = df_target_template[var_name] 
                else:
                    df_fused_sheet[var_name] = np.nan


        fused_data_sheets[f"{sheet_name}_mlr_fused"] = df_fused_sheet.copy()
        print(f"  工作表 '{sheet_name}' 处理完成！")

    # 3. 保存结果
    if fused_data_sheets:
        print(f"\n喵~ 正在将所有融合后的天气数据保存到: {OUTPUT_MLR_EXCEL_PATH}")
        with pd.ExcelWriter(OUTPUT_MLR_EXCEL_PATH) as writer:
            for sheet_name_out, df_out in fused_data_sheets.items():
                df_out.reset_index().to_excel(writer, sheet_name=sheet_name_out, index=False)
        print("所有多点线性回归融合的天气数据已成功保存！")
    else:
        print("喵呜~ 没有任何工作表被成功处理和融合（MLR方法），未生成输出文件。")


if __name__ == "__main__":
    if not os.path.isdir(BASE_WEATHER_DATA_FOLDER):
        print(f"喵呜！错误！找不到天气数据文件夹: '{BASE_WEATHER_DATA_FOLDER}'")
    else:
        try:
            process_all_weather_files_with_mlr()
        except Exception as e_main:
            print(f"喵呜！主程序发生严重错误：{e_main}")
            traceback.print_exc()