# 3_lstm_nwp_complete_v5_colab_paths_fixed_v2.py (新版本名)

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
import time
import traceback

# --- 文件路径和重要的全局设定 ---
DRIVE_BASE_PATH = '/content/drive/MyDrive/elect_cup_2025/' 

# 输入文件路径 (根据主人日志中的 problem4_all.xlsx 和 normalized_weather_idw.xlsx)
POWER_DATA_EXCEL_PATH = os.path.join(DRIVE_BASE_PATH, 'problem4_all.xlsx') 
POWER_TRAIN_SHEET_INPUT = 'train'
POWER_VAL_SHEET_INPUT = 'val' 
POWER_TEST_SHEET_INPUT = 'test'

WEATHER_DATA_EXCEL_PATH = os.path.join(DRIVE_BASE_PATH, 'normalized_weather_idw.xlsx')
WEATHER_HOURLY_SHEET = '1h_normalized' 
WEATHER_DAILY_SHEET = '1d_normalized'  

# 输出文件路径和工作表名
OUTPUT_EXCEL_PATH = os.path.join(DRIVE_BASE_PATH, 'problem3_LSTM_NWP_val_sheet_forecast_results_v5_final.xlsx')
OUTPUT_TRAIN_SHEET_NAME = 'train_data_final' # 明确定义输出的训练数据表名
OUTPUT_VAL_SHEET_NAME = 'val_data_final'     # 明确定义输出的验证数据表名
OUTPUT_TEST_SHEET_NAME = 'test_data_with_predictions'  # 明确定义输出的测试数据表名

# 模型和Scaler保存路径
LSTM_NWP_MODEL_PATH = os.path.join(DRIVE_BASE_PATH, 'lstm_nwp_model_v5_final.keras')
TARGET_SCALER_LSTM_NWP_PATH = os.path.join(DRIVE_BASE_PATH, 'target_min_max_scaler_for_lstm_nwp_v5_final.joblib')

# --- LSTM模型参数设定 ---
N_TIMESTEPS = 96
LSTM_UNITS = 100
EPOCHS = 30 
BATCH_SIZE = 64

# --- 要从天气数据中选取的特征列 ---
HOURLY_WEATHER_FEATURES_TO_USE = [
    'global_tilted_irradiance_instant', 
    'direct_normal_irradiance_instant',
    'temperature_2m',
    'cloud_cover',
    'wind_speed_10m',
]
DAILY_WEATHER_FEATURES_TO_USE = [
    'sunshine_duration',
    'precipitation_hours',
    'wind_speed_10m_mean',
    'cloud_cover_mean'
]

def clean_column_names_v3(df, prefix=""):
    df_cleaned = df.copy() 
    new_cols_map = {}
    for col in df_cleaned.columns:
        name_part = str(col).split(' (')[0] 
        cleaned_name = name_part.replace(' ', '_').replace('/', '_per_').replace('.', '').replace('°', 'deg')
        if prefix:
            new_cols_map[str(col)] = f"{prefix}_{cleaned_name}"
        else:
            new_cols_map[str(col)] = cleaned_name
    df_cleaned.rename(columns=new_cols_map, inplace=True)
    return df_cleaned

def load_and_prepare_data_v5(): # 函数名保持v5
    print("喵~ v5版(修复Excel保存)：开始加载和准备数据...")
    if not os.path.exists(POWER_DATA_EXCEL_PATH):
        raise FileNotFoundError(f"找不到功率数据文件 '{POWER_DATA_EXCEL_PATH}'！")
    if not os.path.exists(WEATHER_DATA_EXCEL_PATH):
        raise FileNotFoundError(f"找不到天气数据文件 '{WEATHER_DATA_EXCEL_PATH}'！")

    df_train_power = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_TRAIN_SHEET_INPUT)
    df_val_power = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_VAL_SHEET_INPUT)
    df_test_power = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_TEST_SHEET_INPUT)

    for df_p, name in [(df_train_power, "训练功率"), (df_val_power, "验证功率"), (df_test_power, "测试功率")]:
        if 'date' not in df_p.columns: raise KeyError(f"'{name}'数据中找不到 'date' 列！({df_p.columns})") # 加上列名方便调试
        df_p['date'] = pd.to_datetime(df_p['date'])
        df_p.set_index('date', inplace=True)
        for col in ['local_time_hour_of_day', 'dateN', 'dayofweek']:
            if col not in df_p.columns:
                if col == 'local_time_hour_of_day': df_p[col] = df_p.index.hour + df_p.index.minute / 60.0
                elif col == 'dateN': df_p[col] = df_p.index.dayofyear
                elif col == 'dayofweek': df_p[col] = df_p.index.dayofweek
    
    xls_weather = pd.ExcelFile(WEATHER_DATA_EXCEL_PATH)
    df_weather_h_orig = pd.read_excel(xls_weather, sheet_name=WEATHER_HOURLY_SHEET)
    df_weather_d_orig = pd.read_excel(xls_weather, sheet_name=WEATHER_DAILY_SHEET)

    for df_w_orig, name_w in [(df_weather_h_orig, "小时天气"), (df_weather_d_orig, "每日天气")]:
        if 'time' not in df_w_orig.columns: raise KeyError(f"'{name_w}'数据中找不到 'time' 列！({df_w_orig.columns})")
        df_w_orig['time'] = pd.to_datetime(df_w_orig['time'])
        df_w_orig.set_index('time', inplace=True)
    
    df_weather_h = clean_column_names_v3(df_weather_h_orig, prefix="h")
    df_weather_d = clean_column_names_v3(df_weather_d_orig, prefix="d")
    
    hourly_features_final_names = [f"h_{str(col).split(' (')[0].replace(' ', '_').replace('/', '_per_').replace('.', '').replace('°', 'deg')}" for col in HOURLY_WEATHER_FEATURES_TO_USE]
    daily_features_final_names = [f"d_{str(col).split(' (')[0].replace(' ', '_').replace('/', '_per_').replace('.', '').replace('°', 'deg')}" for col in DAILY_WEATHER_FEATURES_TO_USE]
    
    print("喵~ v5版(修复Excel保存)：正在合并天气数据到训练、验证、测试集...")
    results_final = []
    for df_power_current, name_dataset in [(df_train_power, "训练集"), (df_val_power, "验证集"), (df_test_power, "测试集")]:
        print(f"  正在处理: {name_dataset}")
        df_merged = df_power_current.copy()
        df_merged = df_merged.sort_index() 

        if not isinstance(df_merged.index, pd.DatetimeIndex):
             df_merged.index = pd.to_datetime(df_merged.index)

        df_weather_h_to_merge = df_weather_h.sort_index()
        if not isinstance(df_weather_h_to_merge.index, pd.DatetimeIndex):
            df_weather_h_to_merge.index = pd.to_datetime(df_weather_h_to_merge.index)

        hourly_cols_present = [col for col in hourly_features_final_names if col in df_weather_h_to_merge.columns]
        if hourly_cols_present:
             df_merged = pd.merge_asof(df_merged, df_weather_h_to_merge[hourly_cols_present], 
                                      left_index=True, right_index=True, direction='backward', 
                                      tolerance=pd.Timedelta(hours=2))
        else:
            print(f"  喵呜警告 ({name_dataset})：小时天气特征列在小时天气数据中均未找到！")
            for col_name in hourly_features_final_names:
                if col_name not in df_merged.columns: df_merged[col_name] = np.nan # 添加空列

        df_weather_d_to_merge = df_weather_d.sort_index()
        if not isinstance(df_weather_d_to_merge.index, pd.DatetimeIndex):
            df_weather_d_to_merge.index = pd.to_datetime(df_weather_d_to_merge.index)
        
        df_weather_d_with_date = df_weather_d_to_merge.copy()
        df_weather_d_with_date['date_only_merge_key'] = df_weather_d_with_date.index.normalize()
        
        df_merged_reset = df_merged.reset_index() # 'date' 成为普通列
        df_merged_reset['date_only_merge_key'] = pd.to_datetime(df_merged_reset['date']).dt.normalize()
        
        daily_cols_present = [col for col in daily_features_final_names if col in df_weather_d_with_date.columns]
        if daily_cols_present:
            df_merged_reset = pd.merge(df_merged_reset, 
                                     df_weather_d_with_date[daily_cols_present + ['date_only_merge_key']],
                                     on='date_only_merge_key', how='left', suffixes=('', '_daily_drop'))
            cols_to_drop_daily = [col for col in df_merged_reset.columns if '_daily_drop' in col]
            if cols_to_drop_daily: df_merged_reset.drop(columns=cols_to_drop_daily, inplace=True)
        else:
            print(f"  喵呜警告 ({name_dataset})：每日天气特征列在每日天气数据中均未找到！")
            for col_name in daily_features_final_names: # 添加空列
                if col_name not in df_merged_reset.columns: df_merged_reset[col_name] = np.nan
        
        if 'date_only_merge_key' in df_merged_reset.columns:
            df_merged_reset.drop(columns=['date_only_merge_key'], inplace=True)
        
        df_merged = df_merged_reset.set_index('date').sort_index() # 重新设置date为索引并排序
        
        df_merged['hour_sin'] = np.sin(2 * np.pi * df_merged['local_time_hour_of_day'] / 24.0)
        df_merged['hour_cos'] = np.cos(2 * np.pi * df_merged['local_time_hour_of_day'] / 24.0)
        df_merged['dayN_sin'] = np.sin(2 * np.pi * df_merged['dateN'] / 365.25)
        df_merged['dayN_cos'] = np.cos(2 * np.pi * df_merged['dateN'] / 365.25)
        df_merged['dayofweek_sin'] = np.sin(2 * np.pi * df_merged['dayofweek'] / 7.0)
        df_merged['dayofweek_cos'] = np.cos(2 * np.pi * df_merged['dayofweek'] / 7.0)
        results_final.append(df_merged)
        
    df_train_final, df_val_final, df_test_final = results_final[0], results_final[1], results_final[2]
    print("数据加载、合并和特征添加完成！")
    
    base_lstm_features = ['power_normalized']
    weather_time_lstm_features_list = [col for col in hourly_features_final_names if col in df_train_final.columns] + \
                                 [col for col in daily_features_final_names if col in df_train_final.columns] + \
                                 ['hour_sin', 'hour_cos', 'dayN_sin', 'dayN_cos', 'dayofweek_sin', 'dayofweek_cos']
    seen_lstm_features = set(base_lstm_features)
    unique_weather_time_lstm = []
    for f_col in weather_time_lstm_features_list:
        if f_col not in seen_lstm_features:
            unique_weather_time_lstm.append(f_col)
            seen_lstm_features.add(f_col)
    final_feature_columns_for_lstm = base_lstm_features + unique_weather_time_lstm

    for df_check in [df_train_final, df_val_final, df_test_final]:
        for col_final in final_feature_columns_for_lstm:
            if col_final not in df_check.columns:
                print(f"喵呜～警告：特征列 '{col_final}' 在数据子集（{df_check.attrs.get('name', '未知')}）中缺失，将填充为0。") # 可以给df加个名字属性
                df_check[col_final] = 0 
    print(f"最终用于LSTM序列的特征列 ({len(final_feature_columns_for_lstm)}个): {final_feature_columns_for_lstm}")
    return df_train_final, df_val_final, df_test_final, final_feature_columns_for_lstm

# (create_sequences_nwp_v2, get_initial_history_nwp_v2, 
#  perform_iterative_forecast_for_period_lstm_nwp_v2, 
#  inverse_transform_predictions_v2 函数定义保持和之前v4版本一致)
# ... (确保这些函数定义在这里，小猫娘不再重复粘贴以求简洁) ...
def create_sequences_nwp_v2(df_with_features, target_col_name, feature_cols_for_sequence, n_timesteps):
    print(f"喵~ v5版(修复Excel保存)：正在创建LSTM序列，回看: {n_timesteps}, 特征: {feature_cols_for_sequence}")
    X, y = [], []
    missing_cols_in_df = [col for col in feature_cols_for_sequence if col not in df_with_features.columns]
    if missing_cols_in_df: raise KeyError(f"创建序列时，以下特征列在DataFrame中找不到: {missing_cols_in_df}")
    if target_col_name not in df_with_features.columns: raise KeyError(f"目标列 '{target_col_name}' 在DataFrame中找不到！")
    data_values = df_with_features[feature_cols_for_sequence].values 
    target_values = df_with_features[target_col_name].values
    if len(data_values) <= n_timesteps:
        print(f"数据太短 ({len(data_values)}条)，无法创建长度为{n_timesteps}的序列！")
        return np.array(X), np.array(y)
    for i in range(len(data_values) - n_timesteps):
        X.append(data_values[i:(i + n_timesteps), :])
        y.append(target_values[i + n_timesteps])    
    return np.array(X), np.array(y)

def get_initial_history_nwp_v2(df_train_all_features, test_period_start_time, n_timesteps_needed, feature_cols_for_sequence):
    if not isinstance(df_train_all_features.index, pd.DatetimeIndex):
        raise TypeError("get_initial_history_nwp_v2 需要 df_train_all_features 的索引是 DatetimeIndex！")
    history_end_time = test_period_start_time - pd.Timedelta(minutes=15)
    relevant_train_data = df_train_all_features[df_train_all_features.index <= history_end_time] 
    if len(relevant_train_data) < n_timesteps_needed:
        raise ValueError(f"训练数据不足以提供 {n_timesteps_needed} 条初始历史 (仅找到 {len(relevant_train_data)} 条在 {test_period_start_time} 之前)。")
    missing_cols_in_hist_df = [col for col in feature_cols_for_sequence if col not in relevant_train_data.columns]
    if missing_cols_in_hist_df:
        raise KeyError(f"获取初始历史时，以下特征列在relevant_train_data中找不到: {missing_cols_in_hist_df}")
    initial_history_df_slice = relevant_train_data[feature_cols_for_sequence].iloc[-n_timesteps_needed:]
    return initial_history_df_slice.values

def perform_iterative_forecast_for_period_lstm_nwp_v2(
                                              trained_lstm_model, initial_history_features_array, 
                                              num_steps_to_forecast, df_test_for_future_nwp_lookup, 
                                              period_start_time_for_nwp, power_col_idx_in_features_list, 
                                              all_feature_names_for_sequence_list):
    predictions_normalized = []
    current_sequence_features = initial_history_features_array.copy() 
    current_time_for_prediction = pd.Timestamp(period_start_time_for_nwp)
    N_ACTUAL_FEATURES = current_sequence_features.shape[1]

    print(f"喵~ v5版(修复Excel保存)：开始为LSTM+NWP进行 {num_steps_to_forecast} 步迭代预测，从 {current_time_for_prediction} 开始...")
    for i in range(num_steps_to_forecast):
        model_input = current_sequence_features.reshape(1, N_TIMESTEPS, N_ACTUAL_FEATURES)
        predicted_norm_power_step = trained_lstm_model.predict(model_input, verbose=0)[0, 0]
        predictions_normalized.append(predicted_norm_power_step)
        
        if i < num_steps_to_forecast - 1:
            next_sequence_start_features = current_sequence_features[1:, :].copy()
            next_actual_timestamp_for_features = current_time_for_prediction + pd.Timedelta(minutes=15)
            try:
                future_features_for_step_series = df_test_for_future_nwp_lookup.loc[next_actual_timestamp_for_features, all_feature_names_for_sequence_list]
                future_features_for_step = future_features_for_step_series.values.copy()
                future_features_for_step[power_col_idx_in_features_list] = predicted_norm_power_step
                new_last_step_features = future_features_for_step
            except KeyError: 
                print(f"喵呜！警告！在测试数据中找不到时间点 {next_actual_timestamp_for_features} 的外部特征，将使用上一步的非功率特征进行填充。")
                new_last_step_features = current_sequence_features[-1, :].copy()
                new_last_step_features[power_col_idx_in_features_list] = predicted_norm_power_step
            current_sequence_features = np.vstack((next_sequence_start_features, new_last_step_features.reshape(1, N_ACTUAL_FEATURES)))
            current_time_for_prediction = next_actual_timestamp_for_features
        if (i + 1) % 96 == 0: print(f"  喵~ LSTM+NWP已完成第 {(i + 1) // 96} 天的预测...")
    print(f"LSTM+NWP周期预测完成！")
    return predictions_normalized

def inverse_transform_predictions_v2(predictions_norm_list, fitted_target_scaler):
    if not predictions_norm_list: return []
    predictions_2d = np.array(predictions_norm_list).reshape(-1, 1)
    if not hasattr(fitted_target_scaler, 'data_min_'):
        raise ValueError("喵呜！用于逆转换的Scaler还没有被拟合过！")
    predictions_actual_scale_2d = fitted_target_scaler.inverse_transform(predictions_2d)
    return predictions_actual_scale_2d.flatten().tolist()


# --- 主程序逻辑 ---
def main_lstm_nwp_v5(): # 版本号更新
    """完整执行 LSTM+NWP 的数据处理、模型训练（使用独立验证集）、预测与保存流程"""
    try:
        df_train_final, df_val_final, df_test_final, final_feature_columns_for_lstm = load_and_prepare_data_v5()
        
        power_normalized_idx = final_feature_columns_for_lstm.index('power_normalized')
        N_FEATURES_ACTUAL = len(final_feature_columns_for_lstm)

        print(f"\n喵~ v5版(修复Excel保存)：正在创建LSTM的训练和验证序列 (时间步长 N_TIMESTEPS={N_TIMESTEPS})...")
        X_train_lstm, y_train_lstm = create_sequences_nwp_v2(df_train_final.fillna(0), 
                                                          target_col_name='power_normalized',
                                                          feature_cols_for_sequence=final_feature_columns_for_lstm,
                                                          n_timesteps=N_TIMESTEPS)
        X_val_lstm, y_val_lstm = create_sequences_nwp_v2(df_val_final.fillna(0),
                                                        target_col_name='power_normalized',
                                                        feature_cols_for_sequence=final_feature_columns_for_lstm,
                                                        n_timesteps=N_TIMESTEPS)

        if X_train_lstm.shape[0] == 0 or X_val_lstm.shape[0] == 0 :
            print("喵呜！LSTM训练或验证数据序列创建失败。程序中止。")
            return
        print(f"LSTM训练数据形状: X: {X_train_lstm.shape}, y: {y_train_lstm.shape}")
        print(f"LSTM验证数据形状: X: {X_val_lstm.shape}, y: {y_val_lstm.shape}")

        print("\n喵~ v5版(修复Excel保存)：开始构建和训练LSTM模型...")
        lstm_model = Sequential([
            Input(shape=(N_TIMESTEPS, N_FEATURES_ACTUAL)),
            LSTM(LSTM_UNITS, activation='tanh', return_sequences=True),
            Dropout(0.2),
            LSTM(LSTM_UNITS // 2, activation='tanh', return_sequences=False),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        lstm_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mean_squared_error')
        print("LSTM模型结构：")
        lstm_model.summary()
        
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001, verbose=1)
        
        start_time = time.time()
        print(f"开始训练模型，共 {EPOCHS} 轮...")
        history = lstm_model.fit(X_train_lstm, y_train_lstm, 
                                 epochs=EPOCHS, 
                                 batch_size=BATCH_SIZE, 
                                 validation_data=(X_val_lstm, y_val_lstm), 
                                 callbacks=[early_stopping, reduce_lr], 
                                 verbose=1, shuffle=True)
        end_time = time.time()
        print(f"LSTM模型训练完成！用时: {end_time - start_time:.2f} 秒。")
        lstm_model.save(LSTM_NWP_MODEL_PATH)
        print(f"LSTM模型已保存到: {LSTM_NWP_MODEL_PATH}")

        df_train_power_for_scaler = pd.read_excel(POWER_DATA_EXCEL_PATH, sheet_name=POWER_TRAIN_SHEET_INPUT)
        if 'power_cleaned' not in df_train_power_for_scaler.columns:
            raise KeyError("喵呜！用于Scaler的原始训练功率数据中找不到 'power_cleaned' 列！")
        
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler.fit(df_train_power_for_scaler[['power_cleaned']].dropna())
        joblib.dump(target_scaler, TARGET_SCALER_LSTM_NWP_PATH)
        print(f"目标逆转换的MinMaxScaler已在 'power_cleaned' 上拟合并保存到: {TARGET_SCALER_LSTM_NWP_PATH}")
        
        df_test_predictions_lstm = df_test_final.copy()
        df_test_predictions_lstm[final_feature_columns_for_lstm] = df_test_predictions_lstm[final_feature_columns_for_lstm].fillna(0)
        df_test_predictions_lstm['predicted_power_normalized_lstm_nwp'] = np.nan
        df_test_predictions_lstm['predicted_power_actual_lstm_nwp'] = np.nan

        df_test_sorted = df_test_predictions_lstm.sort_index()
        if not isinstance(df_test_sorted.index, pd.DatetimeIndex):
            print("喵呜！警告：df_test_sorted的索引在预测前不是DatetimeIndex，尝试再次转换...")
            if 'date' in df_test_sorted.columns: 
                df_test_sorted['date'] = pd.to_datetime(df_test_sorted['date'])
                df_test_sorted = df_test_sorted.set_index('date').sort_index()
            elif df_test_sorted.index.name == 'date' and not isinstance(df_test_sorted.index, pd.DatetimeIndex) : # 如果索引名是date但类型不对
                df_test_sorted = df_test_sorted.reset_index()
                df_test_sorted['date'] = pd.to_datetime(df_test_sorted['date'])
                df_test_sorted = df_test_sorted.set_index('date').sort_index()
            else: 
                 raise TypeError("喵呜！测试集索引在识别周期前不是日期时间类型，且找不到'date'列或索引名不对！")
        
        time_diffs = df_test_sorted.index.to_series().diff() 
        is_new_period_start_mask = time_diffs.isnull() | (time_diffs > pd.Timedelta(minutes=15))
        period_starts_indices = df_test_sorted.index[is_new_period_start_mask]
        
        print(f"\n喵~ v5版(修复Excel保存)：在测试集中识别到 {len(period_starts_indices)} 个预测周期的开始点。")
        if not period_starts_indices.empty: print(period_starts_indices)

        num_steps_per_period = 7 * 24 * 4

        for start_dt_of_period in period_starts_indices:
            print(f"\n--- LSTM+NWP(v5)正在为从 {start_dt_of_period} 开始的7天周期进行预测 ---")
            try:
                initial_history_features = get_initial_history_nwp_v2(
                    df_train_final.fillna(0), 
                    start_dt_of_period,
                    N_TIMESTEPS,
                    final_feature_columns_for_lstm
                )
            except ValueError as e:
                print(f"  {e} 跳过此周期。")
                continue
            
            df_test_current_period_lookup = df_test_sorted[df_test_sorted.index >= start_dt_of_period]
            if df_test_current_period_lookup.empty:
                 print(f"喵呜！测试集中找不到 {start_dt_of_period} 之后的数据。跳过此周期。")
                 continue

            normalized_preds_for_period = perform_iterative_forecast_for_period_lstm_nwp_v2(
                lstm_model, initial_history_features, num_steps_per_period,
                df_test_current_period_lookup, start_dt_of_period, 
                power_normalized_idx, final_feature_columns_for_lstm
            )
            
            current_period_end_time = start_dt_of_period + pd.Timedelta(days=7) - pd.Timedelta(minutes=15)
            target_timestamps_in_test_period = df_test_sorted.loc[start_dt_of_period : current_period_end_time].index
            
            actual_pred_len = len(normalized_preds_for_period)
            target_ts_len = len(target_timestamps_in_test_period)

            if actual_pred_len == 0 and target_ts_len > 0 :
                print(f"  喵呜！周期 {start_dt_of_period} 没有生成预测值，但期望有 {target_ts_len} 个。")
                continue
            if actual_pred_len == 0 and target_ts_len == 0:
                print(f"  喵~ 周期 {start_dt_of_period} 目标时段为空，跳过填充。")
                continue

            if actual_pred_len > target_ts_len:
                normalized_preds_for_period = normalized_preds_for_period[:target_ts_len]
            elif actual_pred_len < target_ts_len:
                target_timestamps_in_test_period = target_timestamps_in_test_period[:actual_pred_len]

            if not target_timestamps_in_test_period.empty and actual_pred_len > 0 :
                df_test_predictions_lstm.loc[target_timestamps_in_test_period, 'predicted_power_normalized_lstm_nwp'] = normalized_preds_for_period
                actual_scale_preds_for_period = inverse_transform_predictions_v2(
                    normalized_preds_for_period, target_scaler
                )
                df_test_predictions_lstm.loc[target_timestamps_in_test_period, 'predicted_power_actual_lstm_nwp'] = actual_scale_preds_for_period
                print(f"  LSTM+NWP周期 {start_dt_of_period} 的预测已填充。")
            else:
                 print(f"  喵呜！周期 {start_dt_of_period} 预测结果为空或在测试集中找不到对应的目标时间戳来填充预测。")

        print(f"\n喵~ v5版(修复Excel保存)：正在将预测结果保存到Excel文件: '{OUTPUT_EXCEL_PATH}'...")
        with pd.ExcelWriter(OUTPUT_EXCEL_PATH) as writer:
            df_train_final.reset_index().to_excel(writer, sheet_name=OUTPUT_TRAIN_SHEET_NAME, index=False)
            df_val_final.reset_index().to_excel(writer, sheet_name=OUTPUT_VAL_SHEET_NAME, index=False) # 喵！保存验证集数据
            df_test_predictions_lstm.reset_index().to_excel(writer, sheet_name=OUTPUT_TEST_SHEET_NAME, index=False)
        print(f"LSTM+NWP预测结果已成功保存！主人快去看看 '{OUTPUT_EXCEL_PATH}' 吧！")

    except FileNotFoundError as e:
        print(f"喵呜！LSTM+NWP(v5)流程：找不到Excel文件 '{e.filename}'。")
    except KeyError as e:
         print(f"喵呜！LSTM+NWP(v5)流程：DataFrame中缺少列 '{e}'。")
         traceback.print_exc()
    except Exception as e:
        print(f"喵呜！LSTM+NWP(v5)流程：发生意料之外的错误：{e}")
        traceback.print_exc()

if __name__ == "__main__":
    main_lstm_nwp_v5()