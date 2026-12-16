# problem4_xgboost_fusion.py

import pandas as pd
import numpy as np
import os
import xgboost as xgb # 召唤XGBoost大宗师！
from sklearn.model_selection import train_test_split # 用于可能的模型验证或早停
from sklearn.impute import SimpleImputer # 用于处理特征中的缺失值
import joblib # 如果需要保存训练好的XGBoost模型
import traceback

# --- 文件路径和全局设定 (与之前MLR版本类似) ---
BASE_WEATHER_DATA_FOLDER = 'problem4_weather_data/'
FILE_PREFIX = '_weather_data.xlsx'
OUTPUT_XGB_EXCEL_PATH = os.path.join(BASE_WEATHER_DATA_FOLDER, 'weather_XG.xlsx') # 文件名体现XGBoost

TARGET_POINT_ID = 1
REFERENCE_POINT_IDS = list(range(2, 10))

SHEET_NAMES = ['1h', '1d']
COLUMN_TO_IGNORE = 'weather_code (wmo code)'

# XGBoost模型参数 (主人可以根据需要进行调优)
XGB_PARAMS = {
    'objective': 'reg:squarederror', # 回归任务，目标是最小化平方误差
    'n_estimators': 100,             # 树的数量 (迭代次数)
    'learning_rate': 0.1,            # 学习率
    'max_depth': 5,                  # 每棵树的最大深度
    'subsample': 0.8,                # 训练每棵树时，随机采样的比例
    'colsample_bytree': 0.8,         # 构建每棵树时，列（特征）的采样比例
    'random_state': 42,              # 随机种子，保证结果可复现
    'n_jobs': -1                     # 使用所有可用的CPU核心
}

def train_and_predict_variable_with_xgboost(variable_name, all_dfs_current_sheet):
    """
    针对单个气象变量，训练一个XGBoost回归模型并进行预测。
    all_dfs_current_sheet: 包含9个DataFrame的列表，df[0]是目标点(数据1)，df[1:]是参考点(数据2-9)。
    """
    print(f"    正在为变量 '{variable_name}' 训练和预测 (XGBoost)...")
    
    df_target = all_dfs_current_sheet[0]
    dfs_reference = all_dfs_current_sheet[1:]

    if variable_name not in df_target.columns:
        print(f"      喵呜警告：目标变量 '{variable_name}' 在数据文件1中不存在，跳过。")
        return pd.Series(np.nan, index=df_target.index, name=variable_name) # 返回全NaN序列

    y_series = df_target[variable_name].copy()

    feature_df_list = []
    feature_col_names = []
    for i, ref_df in enumerate(dfs_reference):
        source_id = REFERENCE_POINT_IDS[i]
        feature_col_name = f"{variable_name}_src{source_id}"
        feature_col_names.append(feature_col_name)
        if ref_df is not None and not ref_df.empty and variable_name in ref_df.columns:
            feature_df_list.append(ref_df[variable_name].rename(feature_col_name))
        else:
            print(f"      喵呜提示：参考数据源 {source_id} 缺少变量 '{variable_name}' 或数据为空，将创建NaN列。")
            # 创建与y_series索引对齐的NaN序列，以便后续imputer能正确处理所有时间点
            nan_series = pd.Series(np.nan, index=y_series.index, name=feature_col_name)
            feature_df_list.append(nan_series)
            
    if not feature_df_list:
        print(f"      喵呜警告：变量 '{variable_name}' 在所有参考数据源中均未找到特征，返回原始目标值。")
        return y_series # 或者返回NaN Series

    X_df_raw = pd.concat(feature_df_list, axis=1)
    
    # 对齐y和X的索引
    # 我们需要用y_series中非NaN的部分来训练，并用X_df_raw中对应的行
    # X_df_raw 和 y_series 应该已经通过 concat 和原始的 df_target 对齐了索引

    # 准备训练数据：只用y_series中非NaN的行进行训练
    train_mask = y_series.notna()
    y_train = y_series[train_mask]
    X_train_for_fit = X_df_raw[train_mask] # 取出对应y_train的X行

    # 处理训练特征中的NaN (用均值填充)
    # Imputer应该在X_train_for_fit上fit，然后用它来transform X_train_for_fit 和 完整的 X_df_raw
    imputer = SimpleImputer(strategy='mean')
    
    if X_train_for_fit.empty or y_train.empty or X_train_for_fit.isnull().all().all(): # 如果全是NaN或者没数据
        print(f"      喵呜警告：变量 '{variable_name}' 清理NaN后没有有效数据进行训练，将返回原始目标值（如果可用）或NaN。")
        return pd.Series(np.nan, index=df_target.index, name=variable_name)
    
    # 在可能包含NaN的训练特征上拟合imputer
    X_train_imputed_fit = imputer.fit_transform(X_train_for_fit)
    
    # 训练XGBoost模型
    # XGBoost可以处理输入特征中的NaN（通过特定方式），但为了流程统一和可控性，我们先填充
    # 如果不填充，可以设置xgb_model = xgb.XGBRegressor(**XGB_PARAMS, missing=np.nan)
    xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
    
    try:
        # print(f"      X_train_imputed_fit shape: {X_train_imputed_fit.shape}, y_train shape: {y_train.shape}")
        if X_train_imputed_fit.shape[0] < 1: # 确保有样本
             raise ValueError("训练样本为空")
        xgb_model.fit(X_train_imputed_fit, y_train)
        print(f"      变量 '{variable_name}' XGBoost模型训练完成。")
    except Exception as e_fit:
        print(f"      喵呜！变量 '{variable_name}' XGBoost模型训练失败: {e_fit}。将返回NaN。")
        return pd.Series(np.nan, index=df_target.index, name=variable_name)

    # 使用训练好的模型对整个时间段的X_df_raw (填充后) 进行预测
    # 确保X_df_raw的列顺序和imputer以及模型训练时一致
    X_predict_imputed = imputer.transform(X_df_raw) # 使用之前fit好的imputer
    
    predicted_values = xgb_model.predict(X_predict_imputed)
    predicted_series = pd.Series(predicted_values, index=X_df_raw.index, name=variable_name)
    
    return predicted_series


def process_all_weather_files_with_xgboost(): # 函数名体现XGBoost
    """
    读取所有9个天气文件，对每个时间点和每个数值变量执行XGBoost回归，
    生成代表光伏电站位置（数据1的位置）的融合天气数据。
    """
    print("喵~ 开始施展XGBoost天气融合魔法！")
    
    fused_data_sheets = {} 

    all_data_by_sheet_and_id = {sheet_name: {} for sheet_name in SHEET_NAMES}
    
    target_file_path = os.path.join(BASE_WEATHER_DATA_FOLDER, f"{TARGET_POINT_ID}{FILE_PREFIX}")
    if not os.path.exists(target_file_path):
        raise FileNotFoundError(f"找不到目标点（数据1）的天气文件 '{target_file_path}'！")
    xls_target = pd.ExcelFile(target_file_path)

    for sheet_name in SHEET_NAMES:
        if sheet_name not in xls_target.sheet_names: continue
        df_target_sheet = pd.read_excel(xls_target, sheet_name=sheet_name)
        if 'time' not in df_target_sheet.columns: raise KeyError(f"目标文件1 '{sheet_name}' 找不到 'time' 列！")
        df_target_sheet['time'] = pd.to_datetime(df_target_sheet['time'])
        df_target_sheet.set_index('time', inplace=True)
        all_data_by_sheet_and_id[sheet_name][TARGET_POINT_ID] = df_target_sheet

    for ref_id in REFERENCE_POINT_IDS:
        file_path = os.path.join(BASE_WEATHER_DATA_FOLDER, f"{ref_id}{FILE_PREFIX}")
        if not os.path.exists(file_path):
            print(f"警告：找不到参考点 {ref_id} 的文件 '{file_path}'。")
            continue
        try:
            xls_ref = pd.ExcelFile(file_path)
            for sheet_name in SHEET_NAMES:
                if sheet_name in xls_ref.sheet_names and sheet_name in all_data_by_sheet_and_id:
                    df_ref_sheet = pd.read_excel(xls_ref, sheet_name=sheet_name)
                    if 'time' not in df_ref_sheet.columns: continue
                    df_ref_sheet['time'] = pd.to_datetime(df_ref_sheet['time'])
                    df_ref_sheet.set_index('time', inplace=True)
                    all_data_by_sheet_and_id[sheet_name][ref_id] = df_ref_sheet
        except Exception as e: print(f"读取参考点 {ref_id} 文件时出错: {e}")

    for sheet_name in SHEET_NAMES:
        if TARGET_POINT_ID not in all_data_by_sheet_and_id.get(sheet_name, {}):
            print(f"工作表 '{sheet_name}' 在数据文件1中缺失，跳过。")
            continue
            
        df_target_template = all_data_by_sheet_and_id[sheet_name][TARGET_POINT_ID]
        df_fused_sheet = pd.DataFrame(index=df_target_template.index)
        print(f"\n--- 正在处理工作表: '{sheet_name}' (XGBoost) ---")

        current_sheet_dfs_ordered = [all_data_by_sheet_and_id[sheet_name].get(TARGET_POINT_ID)]
        # 确保即使某个参考文件缺失或某张表缺失，也用一个带正确索引的空DataFrame或填充NaN的DataFrame占位
        # 以便后续concat能对齐所有时间戳
        base_index = df_target_template.index
        for ref_id in REFERENCE_POINT_IDS:
            df_to_add = all_data_by_sheet_and_id[sheet_name].get(ref_id)
            if df_to_add is None or df_to_add.empty:
                # 创建一个与目标索引对齐的空DataFrame，列名稍后处理
                print(f"喵呜提示：参考数据 {ref_id} 的工作表 '{sheet_name}' 为空或缺失，将用NaN填充。")
                # 为了保持结构，可以先创建一个全NaN的DataFrame，列名在train_and_predict中动态生成
                current_sheet_dfs_ordered.append(pd.DataFrame(index=base_index)) 
            else:
                current_sheet_dfs_ordered.append(df_to_add.reindex(base_index)) # 确保索引对齐

        numeric_cols_for_xgb = []
        for col in df_target_template.columns:
            if col.lower() != COLUMN_TO_IGNORE.lower() and pd.api.types.is_numeric_dtype(df_target_template[col]):
                col_exists_in_any_ref = any(
                    ref_df is not None and col in ref_df.columns for ref_df in current_sheet_dfs_ordered[1:]
                )
                if col_exists_in_any_ref:
                    numeric_cols_for_xgb.append(col)
                else:
                    if col in df_target_template.columns: df_fused_sheet[col] = df_target_template[col]
        
        print(f"  将对以下数值列进行XGBoost预测: {numeric_cols_for_xgb}")

        if COLUMN_TO_IGNORE in df_target_template.columns:
            df_fused_sheet[COLUMN_TO_IGNORE] = df_target_template[COLUMN_TO_IGNORE]
        
        for var_name in numeric_cols_for_xgb:
            predicted_series = train_and_predict_variable_with_xgboost(var_name, current_sheet_dfs_ordered)
            if predicted_series is not None:
                df_fused_sheet[var_name] = predicted_series
            else:
                if var_name in df_target_template.columns: df_fused_sheet[var_name] = df_target_template[var_name] 
                else: df_fused_sheet[var_name] = np.nan
        
        # 确保所有原始模板列都存在于fused_sheet中，如果它们没被处理
        for col in df_target_template.columns:
            if col not in df_fused_sheet.columns:
                df_fused_sheet[col] = df_target_template[col]


        fused_data_sheets[f"{sheet_name}_xgb_fused"] = df_fused_sheet.copy()
        print(f"  工作表 '{sheet_name}' (XGBoost) 处理完成！")

    if fused_data_sheets:
        print(f"\n喵~ 正在将所有XGBoost融合后的天气数据保存到: {OUTPUT_XGB_EXCEL_PATH}")
        with pd.ExcelWriter(OUTPUT_XGB_EXCEL_PATH) as writer:
            for sheet_name_out, df_out in fused_data_sheets.items():
                df_out.reset_index().to_excel(writer, sheet_name=sheet_name_out, index=False)
        print("所有XGBoost融合的天气数据已成功保存！")
    else:
        print("喵呜~ 没有任何工作表被成功处理和融合（XGBoost方法），未生成输出文件。")

if __name__ == "__main__":
    if not os.path.isdir(BASE_WEATHER_DATA_FOLDER):
        print(f"喵呜！错误！找不到天气数据文件夹: '{BASE_WEATHER_DATA_FOLDER}'")
    else:
        try:
            process_all_weather_files_with_xgboost()
        except Exception as e_main:
            print(f"喵呜！主程序发生严重错误：{e_main}")
            traceback.print_exc()